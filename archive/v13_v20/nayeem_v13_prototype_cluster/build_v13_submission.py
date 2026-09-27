import os
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import rankdata

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import (
    compute_eer,
    load_submission_dict,
    fit_calibration_models,
    predict_calibrated_eer
)

def build_v13():
    tracks = [
        ('no_gender', 'English', 'heard', 'no_gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/no_gender/features/English_test_faces.csv', 'nayeem/embeddings/dev_english_voices_wavlm_512.csv'),
        ('no_gender', 'Bangla', 'unheard', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/no_gender/features/Bangla_test_faces.csv', 'nayeem/embeddings/dev_bangla_voices_wavlm_512.csv'),
        ('gender', 'English', 'heard', 'gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/gender/features/English_test_faces.csv', 'nayeem/embeddings/dev_english_voices_wavlm_512.csv'),
        ('gender', 'Bangla', 'unheard', 'gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/gender/features/Bangla_test_faces.csv', 'nayeem/embeddings/dev_bangla_voices_wavlm_512.csv'),
    ]

    v10_zip = repo_root / "nayeem_v10_disentangled/submission_v10_superblend.zip"
    calibrators = fit_calibration_models()
    K = 30
    alpha = 0.40

    print("=" * 80)
    print(" V13: TEST-TIME CROSS-MODAL PROTOTYPE CLUSTERING REFINEMENT (FAME 2024 #2)")
    print("=" * 80)

    out_dir = repo_root / "nayeem_v13_prototype_cluster"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "submission_v13_prototype_cluster.zip"

    new_scores = {}

    for c_idx, (track, lang, cond, mem, f_csv, v_csv) in enumerate(tracks):
        print(f"[*] Processing {track} / {lang}...")
        v10_dict = load_submission_dict(v10_zip, mem)
        pids = list(v10_dict.keys())
        sc = np.array([v10_dict[p] for p in pids])

        f_feat = pd.read_csv(repo_root / f_csv, header=None).values.astype(np.float32)
        f_feat /= np.linalg.norm(f_feat, axis=1, keepdims=True)

        df_wav = pd.read_csv(repo_root / v_csv)
        v_feat = df_wav[df_wav['track_type'] == track].iloc[:, 4:].values.astype(np.float32)
        v_feat /= np.linalg.norm(v_feat, axis=1, keepdims=True)

        c_f = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit_predict(f_feat)
        c_v = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average').fit_predict(v_feat)

        r = rankdata(sc) / len(sc)
        pair_scores = defaultdict(list)
        for i in range(len(pids)):
            pair_scores[(c_f[i], c_v[i])].append(r[i])
        means = {k: np.mean(v) for k, v in pair_scores.items()}
        c_scores = np.array([means[(c_f[i], c_v[i])] for i in range(len(pids))])

        refined = (1.0 - alpha) * r + alpha * c_scores
        new_scores[mem] = dict(zip(pids, refined))

    # Save to zip
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, s_dict in new_scores.items():
            buf = io.StringIO()
            for p, s in s_dict.items():
                buf.write(f"{p} {s:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    print(f"\n[+] Built refined package: {out_zip}")
    res = predict_calibrated_eer(out_zip, calibrators)
    print("\n" + "=" * 80)
    print(f" V13 PROTOTYPE CLUSTERING ESTIMATOR REPORT")
    print("=" * 80)
    print(f" Baseline V10 Raw Proxy EER:       7.06%  -->  V13 Raw Proxy:     {res['raw_proxy_avg']:.2f}%")
    print(f" Baseline V10 CodaBench Real:     28.45%  -->  V13 Predicted Real: {res['calibrated_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m, _, _) in enumerate(tracks):
        print(f"  {t:<10} / {l:<7}: Raw={res['raw_cells'][i]:5.2f}% | Predicted Real={res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    build_v13()
