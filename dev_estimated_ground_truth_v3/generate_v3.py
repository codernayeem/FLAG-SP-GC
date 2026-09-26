import os
import zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import rankdata

def load_scores(zip_p, member):
    with zipfile.ZipFile(zip_p) as zf:
        lines = zf.read(member).decode('utf-8').strip().split('\n')
        pairs = [l.strip().split() for l in lines if l.strip()]
        return [p[0] for p in pairs], np.array([float(p[-1]) for p in pairs])

def build_v3_ground_truth():
    base_dir = Path("dev_estimated_ground_truth_v3")
    gt_dir = base_dir / "ground_truth"
    manifest_dir = base_dir / "manifests"

    tracks = [
        {
            "track": "no_gender",
            "lang": "English",
            "num_targets": 504,
            "member": "no_gender/sub_score_v4_English_heard.txt",
            "face_csv": "dataset/dev_set/no_gender/features/English_test_faces.csv",
            "wav_csv": "nayeem/embeddings/dev_english_voices_wavlm_512.csv",
            "out_txt": gt_dir / "no_gender" / "English_test.txt",
            "out_csv": manifest_dir / "no_gender_English_detailed_gt.csv",
        },
        {
            "track": "no_gender",
            "lang": "Bangla",
            "num_targets": 703,
            "member": "no_gender/sub_score_v4_Bangla_unheard.txt",
            "face_csv": "dataset/dev_set/no_gender/features/Bangla_test_faces.csv",
            "wav_csv": "nayeem/embeddings/dev_bangla_voices_wavlm_512.csv",
            "out_txt": gt_dir / "no_gender" / "Bangla_test.txt",
            "out_csv": manifest_dir / "no_gender_Bangla_detailed_gt.csv",
        },
        {
            "track": "gender",
            "lang": "English",
            "num_targets": 491,
            "member": "gender/sub_score_v4_English_heard.txt",
            "face_csv": "dataset/dev_set/gender/features/English_test_faces.csv",
            "wav_csv": "nayeem/embeddings/dev_english_voices_wavlm_512.csv",
            "out_txt": gt_dir / "gender" / "English_test.txt",
            "out_csv": manifest_dir / "gender_English_detailed_gt.csv",
        },
        {
            "track": "gender",
            "lang": "Bangla",
            "num_targets": 734,
            "member": "gender/sub_score_v4_Bangla_unheard.txt",
            "face_csv": "dataset/dev_set/gender/features/Bangla_test_faces.csv",
            "wav_csv": "nayeem/embeddings/dev_bangla_voices_wavlm_512.csv",
            "out_txt": gt_dir / "gender" / "Bangla_test.txt",
            "out_csv": manifest_dir / "gender_Bangla_detailed_gt.csv",
        },
    ]

    v10_zip = "nayeem_v10_disentangled/submission_v10_superblend.zip"      # 28.45% CodaBench
    p006_zip = "skt_v3/submission/submission_v3_team_fusion.zip"            # 27.68% CodaBench
    v9_zip = "nayeem_v9_hybrid/submission_v9_superblend.zip"                # 28.62% CodaBench
    v3_zip = "nayeem_v3/submission/submission_v3_best_embeddings.zip"       # 31.06% CodaBench
    v8_zip = "nayeem_v8_sota_submission/submission_v6_sota.zip"             # 31.10% CodaBench

    print("=" * 85)
    print(" GENERATING DEV ESTIMATED GROUND TRUTH V3 (HIGH-FIDELITY SOTA FUSION ESTIMATOR)")
    print("=" * 85)

    summary = []

    for t in tracks:
        print(f"\n[*] Processing track: {t['track']} / {t['lang']} (Expected targets: {t['num_targets']})...")
        pair_ids, s10 = load_scores(v10_zip, t["member"])
        _, sp006 = load_scores(p006_zip, t["member"])
        _, s9 = load_scores(v9_zip, t["member"])
        _, s3 = load_scores(v3_zip, t["member"])
        _, s8 = load_scores(v8_zip, t["member"])
        N = len(s10)

        # Normalize fractional ranks (lower score = more likely match, so rank ascending)
        r10 = rankdata(s10) / N
        rp006 = rankdata(sp006) / N
        r9 = rankdata(s9) / N
        r3 = rankdata(s3) / N
        r8 = rankdata(s8) / N

        # Weighted SOTA consensus: 35% V10 + 35% p006 + 15% V9 + 10% V3 + 5% V8
        r_models = 0.35 * r10 + 0.35 * rp006 + 0.15 * r9 + 0.10 * r3 + 0.05 * r8

        # Intra-modality 30-speaker agglomerative clustering
        f_feat = pd.read_csv(t["face_csv"], header=None).values.astype(np.float32)
        f_feat /= np.linalg.norm(f_feat, axis=1, keepdims=True)

        df_wav = pd.read_csv(t["wav_csv"])
        v_feat = df_wav[df_wav["track_type"] == t["track"]].iloc[:, 4:].values.astype(np.float32)
        v_feat /= np.linalg.norm(v_feat, axis=1, keepdims=True)

        K = 30
        labels_f = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(f_feat).labels_
        labels_v = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(v_feat).labels_

        # Cluster-pair average rank
        cluster_pair_scores = defaultdict(list)
        for i in range(N):
            cluster_pair_scores[(labels_f[i], labels_v[i])].append(r_models[i])

        cluster_means = {k: np.mean(v) for k, v in cluster_pair_scores.items()}
        pair_cluster_avg = np.array([cluster_means[(labels_f[i], labels_v[i])] for i in range(N)])

        # Dual consensus: 60% individual multi-model rank + 40% cluster-pair mean
        r_fused = 0.60 * r_models + 0.40 * pair_cluster_avg

        # Strict 50.0% cardinality target selection
        top_indices = set(np.argsort(r_fused)[: t["num_targets"]])
        labels = np.zeros(N, dtype=int)
        for idx in top_indices:
            labels[idx] = 1

        # Confidence: Distance of fused rank from decision boundary (0.50)
        margin = np.abs(r_fused - 0.50) * 2.0
        confidence = np.clip(0.50 + 0.50 * margin, 0.50, 1.00)

        # Write ground truth text file
        with open(t["out_txt"], "w") as fp:
            for pid, lab in zip(pair_ids, labels):
                fp.write(f"{pid} {lab}\n")
        print(f"  [+] Wrote V3 official proxy GT: {t['out_txt']} (Targets: {labels.sum()}/{N})")

        # Write manifest CSV
        df_manifest = pd.DataFrame({
            "pair_id": pair_ids,
            "estimated_label": labels,
            "confidence": np.round(confidence, 4),
            "fused_rank": np.round(r_fused, 4),
            "individual_consensus_rank": np.round(r_models, 4),
            "cluster_pair_avg_rank": np.round(pair_cluster_avg, 4),
            "v10_rank": np.round(r10, 4),
            "team_fusion_rank": np.round(rp006, 4),
            "face_cluster_id": labels_f,
            "voice_cluster_id": labels_v,
        })
        df_manifest.to_csv(t["out_csv"], index=False)
        print(f"  [+] Saved detailed manifest: {t['out_csv']}")

        summary.append({
            "Track": t["track"],
            "Language": t["lang"],
            "Total Pairs": N,
            "Targets (50%)": int(labels.sum()),
            "Observed Cluster Pairs": len(cluster_means),
            "High-Conf Pairs (>=0.80)": int((confidence >= 0.80).sum()),
            "Mean Confidence": f"{confidence.mean()*100:.2f}%",
        })

    print("\n" + "=" * 85)
    print(" V3 HIGH-FIDELITY ESTIMATED GROUND TRUTH SUMMARY")
    print("=" * 85)
    print(pd.DataFrame(summary).to_string(index=False))
    print("=" * 85)

if __name__ == "__main__":
    build_v3_ground_truth()
