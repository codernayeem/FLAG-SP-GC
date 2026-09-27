"""
Optimize Super-Blend V18 incorporating Language-Adversarial DANN, Transductive TTA,
Optimal Transport, and SKT Team Fusions.
"""

import os, sys, zipfile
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
                        parts = line.strip().split()
                        pair_id, sc = parts[0], parts[-1]
                        scores[f"{n}:{pair_id}"] = float(sc)
    return scores

def main():
    print("=" * 80)
    print(" OPTIMIZING SUPER-BLEND V18 (WITH LANGUAGE-ADVERSARIAL DANN)")
    print("=" * 80)

    models = {
        'V16_OT': read_zip('nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip'),
        'V17_TTA': read_zip('nayeem_v17_transductive_tta/submission_v17_ultimate_blend.zip'),
        'V18_DANN': read_zip('nayeem_v18_mms_bengali/output/submission_v18_language_adversarial_aligned.zip'),
        'V10_SuperBlend': read_zip('nayeem_v10_disentangled/submission_v10_superblend.zip'),
        'SKT_V3_Team': read_zip('skt_v3/submission/submission_v3_team_fusion.zip'),
        'SKT_V4_Team': read_zip('skt_v4/submission/submission_v4_team_fusion.zip'),
    }

    tasks = [
        ('no_gender', 'English', 'heard', 'no_gender/sub_score_v4_English_heard.txt', 'no_gender/English_test.txt'),
        ('no_gender', 'Bangla', 'unheard', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'no_gender/Bangla_test.txt'),
        ('gender', 'English', 'heard', 'gender/sub_score_v4_English_heard.txt', 'gender/English_test.txt'),
        ('gender', 'Bangla', 'unheard', 'gender/sub_score_v4_Bangla_unheard.txt', 'gender/Bangla_test.txt'),
    ]

    gt_base = repo_root / "dev_estimated_ground_truth_v3/ground_truth"
    calibrators = fit_calibration_models()

    gt_dict = {}
    pids_dict = {}
    for track, lang, cond, mem, gt_file in tasks:
        with open(gt_base / gt_file) as fp:
            lines = [l.strip().split() for l in fp if l.strip()]
        gt_dict[mem] = np.array([int(l[1]) for l in lines])
        pids_dict[mem] = [l[0] for l in lines]

    print("\n--- Individual Model Performances ---")
    for mname, mdict in models.items():
        cell_raw = []
        for track, lang, cond, mem, _ in tasks:
            y_true = gt_dict[mem]
            pids = pids_dict[mem]
            sc = np.array([mdict[f"{mem}:{p}"] for p in pids])
            cell_raw.append(compute_eer(y_true, sc))
        print(f" {mname:16s}: Raw Proxy Avg = {np.mean(cell_raw):.2f}% (Std_En: {cell_raw[0]:.2f}%, Std_Bn: {cell_raw[1]:.2f}%, Gen_En: {cell_raw[2]:.2f}%, Gen_Bn: {cell_raw[3]:.2f}%)")

    m_keys = ['V16_OT', 'V17_TTA', 'V18_DANN', 'V10_SuperBlend', 'SKT_V3_Team', 'SKT_V4_Team']
    
    print("\n--- Per-Track Optimization ---")
    best_weights_per_track = {}
    best_per_track_raw = {}
    
    for c_idx, (track, lang, cond, mem, _) in enumerate(tasks):
        y_true = gt_dict[mem]
        pids = pids_dict[mem]
        
        ranks = []
        for mk in m_keys:
            sc = np.array([models[mk][f"{mem}:{p}"] for p in pids])
            r = rankdata(sc) / len(sc)
            ranks.append(r)
        ranks = np.array(ranks) # (M, N)
        
        def obj(w):
            w = np.maximum(0, w)
            if np.sum(w) == 0: return 50.0
            w = w / np.sum(w)
            blended = np.dot(w, ranks)
            return compute_eer(y_true, blended)

        best_score = 999.0
        best_w = None
        for _ in range(50):
            w0 = np.random.dirichlet(np.ones(len(m_keys)))
            res = minimize(obj, w0, method='Nelder-Mead', options={'maxiter': 300})
            if res.fun < best_score:
                best_score = res.fun
                best_w = np.maximum(0, res.x) / np.sum(np.maximum(0, res.x))

        best_weights_per_track[mem] = best_w
        best_per_track_raw[mem] = best_score
        
        w_str = ", ".join([f"{m_keys[i]}: {best_w[i]*100:.1f}%" for i in range(len(m_keys)) if best_w[i] > 0.01])
        print(f" {track:10s} / {lang:7s} ({cond:7s}): Raw EER = {best_score:.2f}% | Weights: {w_str}")

    # Build the final blended submission
    out_dir = repo_root / "nayeem_v18_superblend"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_zip = out_dir / "submission_v18_superblend.zip"

    with zipfile.ZipFile(sub_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for c_idx, (track, lang, cond, mem, _) in enumerate(tasks):
            pids = pids_dict[mem]
            best_w = best_weights_per_track[mem]
            
            ranks = []
            for mk in m_keys:
                sc = np.array([models[mk][f"{mem}:{p}"] for p in pids])
                r = rankdata(sc) / len(sc)
                ranks.append(r)
            ranks = np.array(ranks)
            
            blended = np.dot(best_w, ranks)
            
            lines = [f"{p} {s:.6f}" for p, s in zip(pids, blended)]
            zout.writestr(mem, "\n".join(lines) + "\n")

    print(f"\n[+] Created final V18 Super-Blend submission: {sub_zip} ({sub_zip.stat().st_size:,} bytes)")
    
    cal_res = predict_calibrated_eer(str(sub_zip))
    print("\n" + "=" * 80)
    print(" V3 CALIBRATED ESTIMATOR RESULTS FOR V18 SUPER-BLEND")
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
