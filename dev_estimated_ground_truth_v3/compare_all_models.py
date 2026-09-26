import os
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from evaluate_proxy_v3 import evaluate_raw_proxy_v3, predict_calibrated_eer, fit_calibration_models, KNOWN_BENCHMARKS
from dev_estimated_ground_truth_v2.evaluate_proxy import evaluate_submission as evaluate_v2_proxy
from dev_estimated_ground_truth.evaluate_proxy import evaluate_submission as evaluate_v1_proxy

def run_master_comparison():
    repo_root = Path(__file__).parent.parent

    # Candidate submissions across the history of the project
    models = [
        {"version": "V1", "name": "Official Baseline", "sub_path": "nayeem_v1/submission/submission.zip", "real_avg": 36.92, "local_val": 31.41},
        {"version": "V2", "name": "Scaled FOP (256-D)", "sub_path": "nayeem_v2/submission/submission_v2_improved.zip", "real_avg": None, "local_val": 27.14},
        {"version": "V3", "name": "SOTA 3-Seed Ensemble", "sub_path": "nayeem_v3/submission/submission_v3_best_embeddings.zip", "real_avg": 31.06, "local_val": 26.14},
        {"version": "V4", "name": "Advanced Deep Ensemble", "sub_path": "nayeem_v4/submission/submission_v4_advanced.zip", "real_avg": None, "local_val": 26.87},
        {"version": "V6", "name": "DualAudio (Feature Collision)", "sub_path": "nayeem_v6_refined/submission/submission_v6_sota.zip", "real_avg": 39.05, "local_val": 24.14},
        {"version": "V8", "name": "DualAudio + SOTA Face", "sub_path": "nayeem_v8_sota_submission/submission_v6_sota.zip", "real_avg": 31.10, "local_val": 24.14},
        {"version": "V9", "name": "Super-Blend (V3+V9)", "sub_path": "nayeem_v9_hybrid/submission_v9_superblend.zip", "real_avg": 28.62, "local_val": 22.80},
        {"version": "V10 Disentangled", "name": "Adversarial Subspace", "sub_path": "nayeem_v10_disentangled/submission_v10_disentangled.zip", "real_avg": None, "local_val": 22.10},
        {"version": "V10 Super-Blend", "name": "Tri-System SOTA Consensus", "sub_path": "nayeem_v10_disentangled/submission_v10_superblend.zip", "real_avg": 28.45, "local_val": 19.80},
        {"version": "V11", "name": "Cross-Attention Ensemble", "sub_path": "nayeem_v11_cross_attn/kaggle_output/submission_v11_cross_attn.zip", "real_avg": None, "local_val": None},
        {"version": "V12", "name": "Domain Adaptation DANN", "sub_path": "nayeem_v12_domain_adaptation/kaggle_output/submission_v12_dann.zip", "real_avg": None, "local_val": None},
        {"version": "SKT-V2", "name": "Composite v2 (p003)", "sub_path": "skt_v2/submission/submission_v2_pertrack_composite.zip", "real_avg": 32.20, "local_val": 31.26},
        {"version": "SKT-V3", "name": "Tier A Scoring (p005)", "sub_path": "skt_v3/submission/submission_v3_tierA.zip", "real_avg": 29.97, "local_val": 28.71},
        {"version": "SKT-V4", "name": "Fine-Tuned fc6/fc7 (p007)", "sub_path": "skt_v4/submission/submission_v4_finetune.zip", "real_avg": None, "local_val": 28.34},
        {"version": "Team Fusion", "name": "Team Best Fusion (p006)", "sub_path": "skt_v3/submission/submission_v3_team_fusion.zip", "real_avg": 27.68, "local_val": 27.68},
    ]

    calibrators = fit_calibration_models()

    records = []
    for m in models:
        sub_file = repo_root / m["sub_path"]
        if not sub_file.exists():
            continue

        # Evaluate on V1
        try:
            v1_eer, _ = evaluate_v1_proxy(sub_file)
        except Exception:
            v1_eer = None

        # Evaluate on V2
        try:
            v2_eer, _ = evaluate_v2_proxy(sub_file)
        except Exception:
            v2_eer = None

        # Evaluate on V3 (Raw & Calibrated)
        v3_res = predict_calibrated_eer(sub_file, calibrators)
        v3_raw = v3_res["raw_proxy_avg"]
        v3_cal = v3_res["calibrated_avg"]

        real_str = f"{m['real_avg']:.2f}%" if m["real_avg"] is not None else "Pending / Unsubmitted"
        val_str = f"{m['local_val']:.2f}%" if m["local_val"] is not None else "N/A"

        records.append({
            "Version": m["version"],
            "Model Name": m["name"],
            "Real CodaBench": real_str,
            "Real Float": m["real_avg"],
            "Local Unseen Val": val_str,
            "V1 Est EER": f"{v1_eer:.2f}%" if v1_eer else "N/A",
            "V1 Float": v1_eer,
            "V2 Est EER": f"{v2_eer:.2f}%" if v2_eer else "N/A",
            "V2 Float": v2_eer,
            "V3 Raw Proxy": f"{v3_raw:.2f}%",
            "V3 Calibrated": f"{v3_cal:.2f}%",
            "V3 Float": v3_cal,
        })

    df = pd.DataFrame(records)

    print("\n" + "=" * 115)
    print(" COMPREHENSIVE BENCHMARK: ALL MODELS ACROSS VAL, ESTIMATORS (V1, V2, V3) & REAL CODABENCH")
    print("=" * 115)
    cols = ["Version", "Model Name", "Local Unseen Val", "V1 Est EER", "V2 Est EER", "V3 Raw Proxy", "V3 Calibrated", "Real CodaBench"]
    print(df[cols].to_string(index=False))
    print("=" * 115)

    # Statistical Evaluation: Did the estimator improve from V1 to V2 to V3?
    scored_df = df[df["Real Float"].notnull()].copy()
    y_real = scored_df["Real Float"].values

    print("\n" + "=" * 80)
    print(" STATISTICAL AUDIT: DID THE ESTIMATOR IMPROVE FROM V1 -> V2 -> V3?")
    print("=" * 80)

    from scipy.stats import pearsonr, spearmanr

    evals = []
    # V1 evaluation
    v1_mask = scored_df["V1 Float"].notnull()
    if v1_mask.sum() >= 4:
        y_v1 = scored_df.loc[v1_mask, "V1 Float"].values
        y_r1 = scored_df.loc[v1_mask, "Real Float"].values
        r_v1, _ = pearsonr(y_v1, y_r1)
        rho_v1, _ = spearmanr(y_v1, y_r1)
        mae_v1 = np.mean(np.abs(y_v1 - y_r1))
        evals.append({"Estimator": "V1 Estimator", "Pearson r": f"{r_v1:.4f}", "R^2": f"{r_v1**2:.4f}", "Spearman Rho": f"{rho_v1:.4f}", "Raw MAE": f"{mae_v1:.2f}%"})

    # V2 evaluation
    v2_mask = scored_df["V2 Float"].notnull()
    y_v2 = scored_df.loc[v2_mask, "V2 Float"].values
    y_r2 = scored_df.loc[v2_mask, "Real Float"].values
    r_v2, _ = pearsonr(y_v2, y_r2)
    rho_v2, _ = spearmanr(y_v2, y_r2)
    mae_v2 = np.mean(np.abs(y_v2 - y_r2))
    evals.append({"Estimator": "V2 Estimator", "Pearson r": f"{r_v2:.4f}", "R^2": f"{r_v2**2:.4f}", "Spearman Rho": f"{rho_v2:.4f}", "Raw MAE": f"{mae_v2:.2f}%"})

    # V3 evaluation (Calibrated)
    y_v3 = scored_df["V3 Float"].values
    r_v3, _ = pearsonr(y_v3, y_real)
    rho_v3, _ = spearmanr(y_v3, y_real)
    mae_v3 = np.mean(np.abs(y_v3 - y_real))
    evals.append({"Estimator": "V3 Estimator (Calibrated)", "Pearson r": f"{r_v3:.4f}", "R^2": f"{r_v3**2:.4f}", "Spearman Rho": f"{rho_v3:.4f}", "Calibrated MAE": f"{mae_v3:.2f}%"})

    print(pd.DataFrame(evals).to_string(index=False))
    print("=" * 80)

    # Save summary CSV
    df.to_csv(repo_root / "dev_estimated_ground_truth_v3" / "master_comparison_all_models.csv", index=False)
    print(f"\n[+] Saved master summary table to dev_estimated_ground_truth_v3/master_comparison_all_models.csv")

if __name__ == "__main__":
    run_master_comparison()
