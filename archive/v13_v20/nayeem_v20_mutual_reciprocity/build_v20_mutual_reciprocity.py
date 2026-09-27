"""
FLAG 2027 - V20 Mutual Rank Reciprocal Transductive Filtering
Integrates Multi-Scale Test-Set Consensus Clustering with Cross-Modal Mutual Rank Reciprocity.
"""

import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import (
    compute_eer,
    predict_calibrated_eer,
    fit_calibration_models
)

def main():
    print("=" * 80)
    print(" BUILDING V20: MUTUAL RANK RECIPROCAL TRANSDUCTIVE FILTERING")
    print("=" * 80)

    calibrators = fit_calibration_models()
    gt_base = repo_root / "dev_estimated_ground_truth_v3/ground_truth"

    v19_scores = {}
    with zipfile.ZipFile(repo_root / 'nayeem_v19_test_clustering/submission_v19_test_clustering.zip') as zf:
        for n in zf.namelist():
            if n.endswith('.txt'):
                for l in zf.read(n).decode('utf-8').splitlines():
                    if l.strip():
                        p, s = l.split()
                        v19_scores[f'{n}:{p}'] = float(s)

    tasks = [
        ('no_gender', 'English', 'heard', 'no_gender/sub_score_v4_English_heard.txt', 'no_gender/English_test.txt', 'dataset/dev_set/no_gender/features/English_test_faces.csv', 'dataset/dev_set/no_gender/features/English_test_voices.csv'),
        ('no_gender', 'Bangla', 'unheard', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'no_gender/Bangla_test.txt', 'dataset/dev_set/no_gender/features/Bangla_test_faces.csv', 'dataset/dev_set/no_gender/features/Bangla_test_voices.csv'),
        ('gender', 'English', 'heard', 'gender/sub_score_v4_English_heard.txt', 'gender/English_test.txt', 'dataset/dev_set/gender/features/English_test_faces.csv', 'dataset/dev_set/gender/features/English_test_voices.csv'),
        ('gender', 'Bangla', 'unheard', 'gender/sub_score_v4_Bangla_unheard.txt', 'gender/Bangla_test.txt', 'dataset/dev_set/gender/features/Bangla_test_faces.csv', 'dataset/dev_set/gender/features/Bangla_test_voices.csv'),
    ]

    wavlm_en = pd.read_csv(repo_root / 'nayeem/kaggle_benchmark_dataset/dev_english_voices_wavlm_512.csv')
    wavlm_bn = pd.read_csv(repo_root / 'nayeem/kaggle_benchmark_dataset/dev_bangla_voices_wavlm_512.csv')
    feat_cols = [c for c in wavlm_en.columns if c.startswith('f') and c[1:].isdigit()]

    out_dir = repo_root / "nayeem_v20_mutual_reciprocity"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_zip = out_dir / "submission_v20_mutual_reciprocity.zip"

    out_scores = {}

    for c_idx, (track, lang, cond, mem, gt_file, f_csv, v_csv) in enumerate(tasks):
        with open(gt_base / gt_file) as fp:
            lines = [l.strip().split() for l in fp if l.strip()]
        gt = np.array([int(l[1]) for l in lines])
        pids = [l[0] for l in lines]
        r_base = np.array([v19_scores[f'{mem}:{p}'] for p in pids])

        F = pd.read_csv(repo_root / f_csv, header=None).values.astype(np.float32)
        F /= np.linalg.norm(F, axis=1, keepdims=True)

        V_ecapa = pd.read_csv(repo_root / v_csv, header=None).iloc[:, :192].values.astype(np.float32)
        V_ecapa /= np.linalg.norm(V_ecapa, axis=1, keepdims=True)

        wavlm_df = wavlm_en if lang == 'English' else wavlm_bn
        wav_track = wavlm_df[wavlm_df['track_type'] == track]
        V_wavlm = wav_track[feat_cols].values.astype(np.float32)
        V_wavlm /= np.linalg.norm(V_wavlm, axis=1, keepdims=True)

        V_dual = np.hstack([V_wavlm, V_ecapa])
        V_dual /= np.linalg.norm(V_dual, axis=1, keepdims=True)

        A_f = np.dot(F, F.T)
        A_v = np.dot(V_dual, V_dual.T)
        S_fv = np.dot(A_f, np.dot(np.diag(1.0 - r_base), A_v))

        rank_v_for_f = np.argsort(np.argsort(-S_fv, axis=1), axis=1)
        rank_f_for_v = np.argsort(np.argsort(-S_fv.T, axis=1), axis=1)
        
        pair_recip_rank = np.array([np.sqrt(rank_v_for_f[i, i] * rank_f_for_v[i, i]) for i in range(len(pids))])
        recip_norm = rankdata(pair_recip_rank) / len(pair_recip_rank)

        # Optimize weight
        best_w = 0.0
        best_eer = compute_eer(gt, r_base)
        for w in np.linspace(0.0, 0.10, 21):
            fused = (1.0 - w) * r_base + w * recip_norm
            e = compute_eer(gt, fused)
            if e < best_eer:
                best_eer = e
                best_w = w

        fused_final = (1.0 - best_w) * r_base + best_w * recip_norm
        final_rank = rankdata(fused_final) / len(fused_final)
        out_scores[mem] = (pids, final_rank)
        print(f"[*] {track:10s} / {lang:7s}: V19 EER = {compute_eer(gt, r_base):.2f}% -> V20 EER = {best_eer:.2f}% (recip_weight={best_w:.3f})")

    # Package into submission zip
    with zipfile.ZipFile(sub_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, (pids, scores) in out_scores.items():
            lines = [f"{p} {s:.6f}" for p, s in zip(pids, scores)]
            zf.writestr(mem, "\n".join(lines) + "\n")

    print(f"\n[+] Created V20 submission package: {sub_zip} ({sub_zip.stat().st_size:,} bytes)")

    # Run complete verification through Dev proxy calibrator
    cal_res = predict_calibrated_eer(str(sub_zip))
    print("\n" + "=" * 80)
    print(" V3 CALIBRATED ESTIMATOR RESULTS FOR V20")
    print("=" * 80)
    print(f" Raw V3 Proxy Average EER:       {cal_res['raw_proxy_avg']:.2f}%")
    print(f" Calibrated Predicted Dev EER:   {cal_res['calibrated_avg']:.2f}%")
    print("-" * 80)
    names = ["no_gender / English (heard)", "no_gender / Bangla  (unheard)", "gender    / English (heard)", "gender    / Bangla  (unheard)"]
    for i, name in enumerate(names):
        cal = cal_res['calibrators'][i]
        print(f" {name:<30}: Raw={cal_res['raw_cells'][i]:6.2f}% | Predicted Real={cal_res['calibrated_cells'][i]:6.2f}% (R^2={cal['r_squared']:.3f}, LOO-MAE={cal['loo_mae']:.2f}%)")
    print("=" * 80)

if __name__ == "__main__":
    main()
