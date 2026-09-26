import os
import zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

def load_scores(zip_p, member):
    with zipfile.ZipFile(zip_p) as zf:
        lines = zf.read(member).decode('utf-8').strip().split('\n')
        pairs = [l.strip().split() for l in lines if l.strip()]
        return [p[0] for p in pairs], np.array([float(p[1]) for p in pairs])

def build_v2_ground_truth():
    base_dir = Path("dev_estimated_ground_truth_v2")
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

    v1_zip = "nayeem_v1/submission/submission.zip"
    v3_zip = "nayeem_v3/submission/submission_v3_best_embeddings.zip"
    v8_zip = "nayeem_v8_sota_submission/submission_v6_sota.zip"

    print("=" * 80)
    print(" GENERATING DEV ESTIMATED GROUND TRUTH V2 (CLUSTER-PAIR AVERAGE FORMULATION)")
    print("=" * 80)

    summary = []

    for t in tracks:
        print(f"\n[*] Processing track: {t['track']} / {t['lang']} (Expected targets: {t['num_targets']})...")
        pair_ids, s1 = load_scores(v1_zip, t["member"])
        _, s3 = load_scores(v3_zip, t["member"])
        _, s8 = load_scores(v8_zip, t["member"])
        N = len(s3)

        # Consensus fractional rank
        r1 = np.argsort(np.argsort(s1)) / (N - 1.0)
        r3 = np.argsort(np.argsort(s3)) / (N - 1.0)
        r8 = np.argsort(np.argsort(s8)) / (N - 1.0)

        if t["lang"] == "English":
            r_models = 0.50 * r3 + 0.35 * r8 + 0.15 * r1
        else:
            r_models = 0.50 * r8 + 0.35 * r3 + 0.15 * r1

        # Intra-modality 30-speaker clustering
        f_feat = pd.read_csv(t["face_csv"], header=None).values.astype(np.float32)
        f_feat /= np.linalg.norm(f_feat, axis=1, keepdims=True)

        df_wav = pd.read_csv(t["wav_csv"])
        v_feat = df_wav[df_wav["track_type"] == t["track"]].iloc[:, 4:].values.astype(np.float32)
        v_feat /= np.linalg.norm(v_feat, axis=1, keepdims=True)

        K = 30
        labels_f = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(f_feat).labels_
        labels_v = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit(v_feat).labels_

        # Compute average match score across each observed (face_cluster, voice_cluster) combo
        cluster_pair_scores = defaultdict(list)
        for i in range(N):
            cluster_pair_scores[(labels_f[i], labels_v[i])].append(r_models[i])

        cluster_means = {k: np.mean(v) for k, v in cluster_pair_scores.items()}
        print(f"  Observed unique (face_cluster, voice_cluster) pairs: {len(cluster_means)}")

        # Assign cluster-pair mean back to each individual pair
        pair_cluster_avg = np.array([cluster_means[(labels_f[i], labels_v[i])] for i in range(N)])

        # Select top num_targets matching exact 50.0% cardinality
        top_indices = set(np.argsort(pair_cluster_avg)[: t["num_targets"]])
        labels = np.zeros(N, dtype=int)
        for idx in top_indices:
            labels[idx] = 1

        # Confidence: Margin of cluster-pair average from median (0.50)
        margin = np.abs(pair_cluster_avg - 0.50) * 2.0
        confidence = np.clip(0.50 + 0.50 * margin, 0.50, 1.00)

        # Write ground truth text file
        with open(t["out_txt"], "w") as fp:
            for pid, lab in zip(pair_ids, labels):
                fp.write(f"{pid} {lab}\n")
        print(f"  [+] Wrote official proxy GT: {t['out_txt']} (Targets: {labels.sum()}/{N})")

        # Write manifest CSV
        df_manifest = pd.DataFrame({
            "pair_id": pair_ids,
            "estimated_label": labels,
            "confidence": np.round(confidence, 4),
            "cluster_pair_avg_rank": np.round(pair_cluster_avg, 4),
            "individual_consensus_rank": np.round(r_models, 4),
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
        })

    print("\n" + "=" * 80)
    print(" V2 CLUSTER-AVERAGE GROUND TRUTH SUMMARY")
    print("=" * 80)
    print(pd.DataFrame(summary).to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    build_v2_ground_truth()
