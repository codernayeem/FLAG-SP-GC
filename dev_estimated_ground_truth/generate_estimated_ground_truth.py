import os
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

def load_submission_scores(zip_path, member):
    with zipfile.ZipFile(zip_path) as zf:
        lines = zf.read(member).decode('utf-8').strip().split('\n')
        pairs = [l.strip().split() for l in lines if l.strip()]
        return {p[0]: float(p[1]) for p in pairs}

def build_upgraded_ground_truth():
    base_dir = Path("dev_estimated_ground_truth")
    gt_dir = base_dir / "ground_truth"
    (gt_dir / "gender").mkdir(parents=True, exist_ok=True)
    (gt_dir / "no_gender").mkdir(parents=True, exist_ok=True)
    manifest_dir = base_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    tracks = [
        {
            "track": "no_gender",
            "lang": "English",
            "member": "no_gender/sub_score_v4_English_heard.txt",
            "txt_path": "dataset/dev_set/no_gender/English_test.txt",
            "faces_vgg_csv": "dataset/dev_set/no_gender/features/English_test_faces.csv",
            "voices_ecapa_csv": "dataset/dev_set/no_gender/features/English_test_voices.csv",
            "wavlm_csv": "nayeem/embeddings/dev_english_voices_wavlm_512.csv",
            "num_targets": 504,
            "out_txt": gt_dir / "no_gender" / "English_test.txt",
            "out_csv": manifest_dir / "no_gender_English_detailed_gt.csv",
        },
        {
            "track": "no_gender",
            "lang": "Bangla",
            "member": "no_gender/sub_score_v4_Bangla_unheard.txt",
            "txt_path": "dataset/dev_set/no_gender/Bangla_test.txt",
            "faces_vgg_csv": "dataset/dev_set/no_gender/features/Bangla_test_faces.csv",
            "voices_ecapa_csv": "dataset/dev_set/no_gender/features/Bangla_test_voices.csv",
            "wavlm_csv": "nayeem/embeddings/dev_bangla_voices_wavlm_512.csv",
            "num_targets": 703,
            "out_txt": gt_dir / "no_gender" / "Bangla_test.txt",
            "out_csv": manifest_dir / "no_gender_Bangla_detailed_gt.csv",
        },
        {
            "track": "gender",
            "lang": "English",
            "member": "gender/sub_score_v4_English_heard.txt",
            "txt_path": "dataset/dev_set/gender/English_test.txt",
            "faces_vgg_csv": "dataset/dev_set/gender/features/English_test_faces.csv",
            "voices_ecapa_csv": "dataset/dev_set/gender/features/English_test_voices.csv",
            "wavlm_csv": "nayeem/embeddings/dev_english_voices_wavlm_512.csv",
            "num_targets": 491,
            "out_txt": gt_dir / "gender" / "English_test.txt",
            "out_csv": manifest_dir / "gender_English_detailed_gt.csv",
        },
        {
            "track": "gender",
            "lang": "Bangla",
            "member": "gender/sub_score_v4_Bangla_unheard.txt",
            "txt_path": "dataset/dev_set/gender/Bangla_test.txt",
            "faces_vgg_csv": "dataset/dev_set/gender/features/Bangla_test_faces.csv",
            "voices_ecapa_csv": "dataset/dev_set/gender/features/Bangla_test_voices.csv",
            "wavlm_csv": "nayeem/embeddings/dev_bangla_voices_wavlm_512.csv",
            "num_targets": 734,
            "out_txt": gt_dir / "gender" / "Bangla_test.txt",
            "out_csv": manifest_dir / "gender_Bangla_detailed_gt.csv",
        },
    ]

    v1_zip = "nayeem_v1/submission/submission.zip"
    v3_zip = "nayeem_v3/submission/submission_v3_best_embeddings.zip"
    v8_zip = "nayeem_v8_sota_submission/submission_v6_sota.zip"

    print("=" * 80)
    print(" GENERATING UPGRADED DEV SET ESTIMATED GROUND TRUTH (30-SPEAKER MANIFOLD)")
    print("=" * 80)

    summary_rows = []

    for t in tracks:
        print(f"\n[*] Processing track: {t['track']} / {t['lang']} (Expected targets: {t['num_targets']})...")

        # 1. Load pair metadata
        with open(t["txt_path"]) as fp:
            raw_lines = [l.strip().split() for l in fp if l.strip()]
        pair_ids = [p[0] for p in raw_lines]
        N = len(pair_ids)
        assert N == t["num_targets"] * 2

        # 2. Load model predictions
        s1_map = load_submission_scores(v1_zip, t["member"])
        s3_map = load_submission_scores(v3_zip, t["member"])
        s8_map = load_submission_scores(v8_zip, t["member"])

        s1 = np.array([s1_map[k] for k in pair_ids])
        s3 = np.array([s3_map[k] for k in pair_ids])
        s8 = np.array([s8_map[k] for k in pair_ids])

        # Fractional ranks (0 = closest / match, 1 = furthest / non-match)
        r1 = np.argsort(np.argsort(s1)) / (N - 1.0)
        r3 = np.argsort(np.argsort(s3)) / (N - 1.0)
        r8 = np.argsort(np.argsort(s8)) / (N - 1.0)

        # Consensus rank between V3 and V8
        if t["lang"] == "English":
            r_models = 0.50 * r3 + 0.35 * r8 + 0.15 * r1
        else:
            r_models = 0.50 * r8 + 0.35 * r3 + 0.15 * r1

        # 3. Load intra-modality features
        f_feat = pd.read_csv(t["faces_vgg_csv"], header=None).values.astype(np.float32)
        f_feat /= np.linalg.norm(f_feat, axis=1, keepdims=True)

        v_ecapa = pd.read_csv(t["voices_ecapa_csv"], header=None).values.astype(np.float32)
        v_ecapa /= np.linalg.norm(v_ecapa, axis=1, keepdims=True)

        df_wav = pd.read_csv(t["wavlm_csv"])
        df_wav_track = df_wav[df_wav["track_type"] == t["track"]].reset_index(drop=True)
        v_wavlm = df_wav_track.iloc[:, 4:].values.astype(np.float32)
        v_wavlm /= np.linalg.norm(v_wavlm, axis=1, keepdims=True)

        v_fused = np.hstack([v_ecapa, v_wavlm])
        v_fused /= np.linalg.norm(v_fused, axis=1, keepdims=True)

        # 4. Global 30-Speaker Latent Identity Clustering (K=30)
        K = 30
        clust_f30 = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(f_feat)
        clust_v30 = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(v_fused)

        # Compute 30 centroids
        c_f = np.array([f_feat[clust_f30.labels_ == k].mean(axis=0) for k in range(K)])
        c_v = np.array([v_fused[clust_v30.labels_ == k].mean(axis=0) for k in range(K)])
        c_f /= np.linalg.norm(c_f, axis=1, keepdims=True)
        c_v /= np.linalg.norm(c_v, axis=1, keepdims=True)

        # Soft cluster assignment (temperature tau = 0.12)
        tau = 0.12
        sim_f = np.dot(f_feat, c_f.T) / tau
        p_f = np.exp(sim_f - sim_f.max(axis=1, keepdims=True))
        p_f /= p_f.sum(axis=1, keepdims=True)

        sim_v = np.dot(v_fused, c_v.T) / tau
        p_v = np.exp(sim_v - sim_v.max(axis=1, keepdims=True))
        p_v /= p_v.sum(axis=1, keepdims=True)

        # Cross-modal 30x30 identity affinity matrix W
        sim_cross = 1.0 - r_models
        W = np.zeros((K, K))
        for i in range(N):
            W += np.outer(p_f[i], p_v[i]) * sim_cross[i]
        W /= W.sum()

        # Manifold identity co-membership score
        manifold_sim = np.array([np.dot(p_f[i], np.dot(W, p_v[i])) for i in range(N)])
        r_manifold = 1.0 - (np.argsort(np.argsort(manifold_sim)) / (N - 1.0))

        # 5. Local Micro-Cluster Consistency (Connected Components sim > 0.82)
        sim_ff = np.dot(f_feat, f_feat.T)
        sim_vv = np.dot(v_fused, v_fused.T)
        _, labels_fc = connected_components(csr_matrix(sim_ff > 0.82))
        _, labels_vc = connected_components(csr_matrix(sim_vv > 0.82))

        # Regularize over micro-clusters
        pair_cluster_keys = [(labels_fc[i], labels_vc[i]) for i in range(N)]
        cluster_means = {}
        for i, ck in enumerate(pair_cluster_keys):
            cluster_means.setdefault(ck, []).append(r_models[i])

        r_micro = np.array([np.mean(cluster_means[ck]) for ck in pair_cluster_keys])

        # 6. Tri-Scale Unified Ranking
        # 70% model consensus + 15% 30-speaker macro-manifold + 15% micro-cluster smoothing
        r_final = 0.70 * r_models + 0.15 * r_manifold + 0.15 * r_micro

        # 7. Exact 50.0% Cardinality Selection
        top_k_indices = set(np.argsort(r_final)[: t["num_targets"]])
        labels = np.zeros(N, dtype=int)
        for idx in top_k_indices:
            labels[idx] = 1

        # 8. High-Confidence Calibration [0.50, 1.00]
        v1_vote = (r1 < 0.50).astype(int)
        v3_vote = (r3 < 0.50).astype(int)
        v8_vote = (r8 < 0.50).astype(int)
        agreement = (v1_vote == labels).astype(float) + (v3_vote == labels).astype(float) + (v8_vote == labels).astype(float)
        margin = np.abs(r_final - 0.50) * 2.0
        confidence = np.clip(0.50 + 0.30 * (agreement / 3.0) + 0.20 * margin, 0.50, 1.00)

        high_conf_n = int((confidence >= 0.80).sum())
        high_conf_pct = high_conf_n / N * 100

        print(f"  [+] 30-Speaker Manifold Alignment: K={K}, Softmax entropy face={-np.mean(np.sum(p_f*np.log(p_f+1e-9), axis=1)):.2f}")
        print(f"  [+] Exact targets selected: {labels.sum()} / {N} (50.0%)")
        print(f"  [+] High-confidence pairs (>=0.80): {high_conf_n} / {N} ({high_conf_pct:.1f}%)")

        # 9. Write ground truth text file
        with open(t["out_txt"], "w") as fp:
            for pid, lab in zip(pair_ids, labels):
                fp.write(f"{pid} {lab}\n")
        print(f"  [+] Wrote official proxy GT: {t['out_txt']}")

        # 10. Write detailed manifest CSV
        df_detailed = pd.DataFrame({
            "pair_id": pair_ids,
            "estimated_label": labels,
            "confidence": np.round(confidence, 4),
            "v1_rank": np.round(r1, 4),
            "v3_rank": np.round(r3, 4),
            "v8_rank": np.round(r8, 4),
            "manifold_rank": np.round(r_manifold, 4),
            "regularized_rank": np.round(r_final, 4),
            "face_speaker_cluster": clust_f30.labels_,
            "voice_speaker_cluster": clust_v30.labels_,
        })
        df_detailed.to_csv(t["out_csv"], index=False)
        print(f"  [+] Saved detailed manifest: {t['out_csv']}")

        summary_rows.append({
            "Track": t["track"],
            "Language": t["lang"],
            "Total Pairs": N,
            "Targets (50%)": int(labels.sum()),
            "High-Conf Pairs": high_conf_n,
            "High-Conf %": f"{high_conf_pct:.1f}%",
        })

    print("\n" + "=" * 80)
    print(" 30-SPEAKER UPGRADED ESTIMATED GROUND TRUTH SUMMARY")
    print("=" * 80)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    build_upgraded_ground_truth()
