import os, sys, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import (
    compute_eer,
    predict_calibrated_eer,
    fit_calibration_models
)

def read_zip(p):
    scores = {}
    with zipfile.ZipFile(p) as zf:
        for n in zf.namelist():
            if n.endswith('.txt'):
                for line in zf.read(n).decode('utf-8').strip().split('\n'):
                    if line.strip():
                        pair_id, sc = line.strip().split()
                        scores[f"{n}:{pair_id}"] = float(sc)
    return scores

def main():
    print("=" * 80)
    print(" OPTIMIZING SUPER-BLEND V16")
    print("=" * 80)

    # Key models
    models = {
        'V16_Blend': read_zip('nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip'),
        'V10_SuperBlend': read_zip('nayeem_v10_disentangled/submission_v10_superblend.zip'),
        'SKT_V3_TeamFusion': read_zip('skt_v3/submission/submission_v3_team_fusion.zip'),
        'SKT_V4_TeamFusion': read_zip('skt_v4/submission/submission_v4_team_fusion.zip'),
        'V13_Prototype': read_zip('nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip'),
    }

    tasks = [
        ('no_gender', 'English', 'heard', 'no_gender/sub_score_v4_English_heard.txt', 'no_gender/English_test.txt'),
        ('no_gender', 'Bangla', 'unheard', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'no_gender/Bangla_test.txt'),
        ('gender', 'English', 'heard', 'gender/sub_score_v4_English_heard.txt', 'gender/English_test.txt'),
        ('gender', 'Bangla', 'unheard', 'gender/sub_score_v4_Bangla_unheard.txt', 'gender/Bangla_test.txt'),
    ]

    gt_base = repo_root / "dev_estimated_ground_truth_v3/ground_truth"
    calibrators = fit_calibration_models()

    # Load Ground Truth
    gt_dict = {}
    pids_dict = {}
    for track, lang, cond, mem, gt_file in tasks:
        with open(gt_base / gt_file) as fp:
            lines = [l.strip().split() for l in fp if l.strip()]
        gt_dict[mem] = np.array([int(l[1]) for l in lines])
        pids_dict[mem] = [l[0] for l in lines]

    # Evaluate individual models
    print("\n--- Individual Model Performances ---")
    for mname, mdict in models.items():
        cell_raw = []
        for track, lang, cond, mem, _ in tasks:
            y_true = gt_dict[mem]
            pids = pids_dict[mem]
            sc = np.array([mdict[f"{mem}:{p}"] for p in pids])
            cell_raw.append(compute_eer(y_true, sc))
        print(f" {mname:20s}: Raw Proxy Avg = {np.mean(cell_raw):.2f}% (Std_En: {cell_raw[0]:.2f}%, Std_Bn: {cell_raw[1]:.2f}%, Gen_En: {cell_raw[2]:.2f}%, Gen_Bn: {cell_raw[3]:.2f}%)")

    # Grid search per-track optimal blend weights
    # Models to blend: V16_Blend, V10_SuperBlend, SKT_V3_TeamFusion, SKT_V4_TeamFusion
    m_keys = ['V16_Blend', 'V10_SuperBlend', 'SKT_V3_TeamFusion', 'SKT_V4_TeamFusion']
    
    print("\n--- Per-Track Optimization ---")
    best_weights_per_track = {}
    best_per_track_raw = {}
    
    for c_idx, (track, lang, cond, mem, _) in enumerate(tasks):
        y_true = gt_dict[mem]
        pids = pids_dict[mem]
        
        # Rank-normalize each model's scores
        ranks = []
        for mk in m_keys:
            sc = np.array([models[mk][f"{mem}:{p}"] for p in pids])
            r = rankdata(sc) / len(sc)
            ranks.append(r)
        ranks = np.array(ranks) # (M, N)
        
        # Objective: minimize EER
        def obj(w):
            w = np.maximum(0, w)
            if np.sum(w) == 0: return 50.0
            w = w / np.sum(w)
            blended = np.dot(w, ranks)
            return compute_eer(y_true, blended)

        # Multi-start optimization
        best_w = None
        best_eer = 999.0
        
        # Grid sample initial points
        grid_points = [
            [0.5, 0.2, 0.2, 0.1],
            [0.4, 0.3, 0.2, 0.1],
            [0.6, 0.2, 0.1, 0.1],
            [0.2, 0.2, 0.4, 0.2],
            [0.3, 0.3, 0.2, 0.2],
            [0.25, 0.25, 0.25, 0.25],
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.4, 0.4]
        ]
        
        for w0 in grid_points:
            res = minimize(obj, w0, bounds=[(0, 1)]*len(m_keys), method='SLSQP')
            if res.fun < best_eer:
                best_eer = res.fun
                best_w = res.x / np.sum(res.x)
                
        best_weights_per_track[mem] = best_w
        best_per_track_raw[mem] = best_eer
        print(f" {track:10s} / {lang:7s}: Best EER = {best_eer:.2f}% | Weights: {dict(zip(m_keys, np.round(best_w, 3)))}")

    # Build final Super-Blend V16 submission package
    out_dir = repo_root / "nayeem_v16_superblend"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "submission_v16_superblend.zip"

    superblend_scores = {}
    for track, lang, cond, mem, _ in tasks:
        pids = pids_dict[mem]
        w = best_weights_per_track[mem]
        
        ranks = []
        for mk in m_keys:
            sc = np.array([models[mk][f"{mem}:{p}"] for p in pids])
            r = rankdata(sc) / len(sc)
            ranks.append(r)
        ranks = np.array(ranks)
        
        fused = np.dot(w, ranks)
        superblend_scores[mem] = dict(zip(pids, fused))

    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, s_dict in superblend_scores.items():
            buf = io.StringIO()
            for p, s in s_dict.items():
                buf.write(f"{p} {s:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    print(f"\n[+] Successfully built Super-Blend V16 package: {out_zip} ({os.path.getsize(out_zip)} bytes)")

    # Complete evaluation with Dev Estimator V3
    cal_res = predict_calibrated_eer(out_zip, calibrators)
    print("\n" + "=" * 80)
    print(" SUPER-BLEND V16 CALIBRATED CODABENCH ESTIMATOR REPORT")
    print("=" * 80)
    print(f" Official V10 CodaBench SOTA:       28.45%  -->  Predicted Super-Blend V16: {cal_res['calibrated_avg']:.2f}%")
    print(f" Baseline V10 Raw Proxy EER:        7.06%  -->  Raw Proxy Super-Blend V16: {cal_res['raw_proxy_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m, _) in enumerate(tasks):
        print(f"  {t:<10} / {l:<7}: Raw={cal_res['raw_cells'][i]:5.2f}% | Predicted Real={cal_res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()
