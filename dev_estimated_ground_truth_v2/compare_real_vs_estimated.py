import os
import sys
from pathlib import Path
import pandas as pd
from evaluate_proxy import evaluate_submission

def run_comparison():
    models = [
        {
            "version": "V1",
            "name": "Official Baseline",
            "sub_path": "nayeem_v1/submission/submission.zip",
            "real_avg": 36.92,
            "real_cells": {
                ("no_gender", "English"): 32.54,
                ("no_gender", "Bangla"): 38.12,
                ("gender", "English"): 32.99,
                ("gender", "Bangla"): 44.01,
            }
        },
        {
            "version": "V3",
            "name": "SOTA 3-Seed Ensemble",
            "sub_path": "nayeem_v3/submission/submission_v3_best_embeddings.zip",
            "real_avg": 31.06,
            "real_cells": {
                ("no_gender", "English"): 24.21,
                ("no_gender", "Bangla"): 29.02,
                ("gender", "English"): 31.36,
                ("gender", "Bangla"): 39.65,
            }
        },
        {
            "version": "V8",
            "name": "DualAudio + SOTA Face",
            "sub_path": "nayeem_v8_sota_submission/submission_v6_sota.zip",
            "real_avg": 31.10,
            "real_cells": {
                ("no_gender", "English"): 25.20,
                ("no_gender", "Bangla"): 28.59,
                ("gender", "English"): 31.77,
                ("gender", "Bangla"): 38.83,
            }
        },
    ]

    print("\n" + "=" * 95)
    print(" V2 BENCHMARK COMPARISON: REAL CODABENCH EER vs V2 ESTIMATED PROXY EER")
    print("=" * 95)

    comparison_rows = []

    project_root = Path(__file__).parent.parent
    for m in models:
        sub_file = project_root / m["sub_path"]
        avg_est, cells_est = evaluate_submission(sub_file)
        row = {
            "Version": m["version"],
            "Model Name": m["name"],
            "Real Avg EER": f"{m['real_avg']:.2f}%",
            "V2 Est Avg EER": f"{avg_est:.2f}%",
            "Avg Delta": f"{avg_est - m['real_avg']:+.2f}%",
            "Real Std_En": f"{m['real_cells'][('no_gender', 'English')]:.2f}%",
            "Est Std_En": f"{cells_est[('no_gender', 'English')]:.2f}%",
            "Real Std_Bn": f"{m['real_cells'][('no_gender', 'Bangla')]:.2f}%",
            "Est Std_Bn": f"{cells_est[('no_gender', 'Bangla')]:.2f}%",
            "Real Gen_En": f"{m['real_cells'][('gender', 'English')]:.2f}%",
            "Est Gen_En": f"{cells_est[('gender', 'English')]:.2f}%",
            "Real Gen_Bn": f"{m['real_cells'][('gender', 'Bangla')]:.2f}%",
            "Est Gen_Bn": f"{cells_est[('gender', 'Bangla')]:.2f}%",
        }
        comparison_rows.append(row)

    print("\n" + "=" * 95)
    print(" V2 FINAL SIDE-BY-SIDE SUMMARY TABLE")
    print("=" * 95)
    df_comp = pd.DataFrame(comparison_rows)
    print(df_comp[["Version", "Model Name", "Real Avg EER", "V2 Est Avg EER", "Avg Delta"]].to_string(index=False))
    print("\n" + "-" * 95)
    print("Detailed Cell Breakdown:")
    for r in comparison_rows:
        print(f"\n[{r['Version']} - {r['Model Name']}]")
        print(f"  no_gender / English (heard):   Real = {r['Real Std_En']:7s} | V2 Est = {r['Est Std_En']:7s} (Diff: {float(r['Est Std_En'][:-1]) - float(r['Real Std_En'][:-1]):+.2f}%)")
        print(f"  no_gender / Bangla  (unheard): Real = {r['Real Std_Bn']:7s} | V2 Est = {r['Est Std_Bn']:7s} (Diff: {float(r['Est Std_Bn'][:-1]) - float(r['Real Std_Bn'][:-1]):+.2f}%)")
        print(f"  gender    / English (heard):   Real = {r['Real Gen_En']:7s} | V2 Est = {r['Est Gen_En']:7s} (Diff: {float(r['Est Gen_En'][:-1]) - float(r['Real Gen_En'][:-1]):+.2f}%)")
        print(f"  gender    / Bangla  (unheard): Real = {r['Real Gen_Bn']:7s} | V2 Est = {r['Est Gen_Bn']:7s} (Diff: {float(r['Est Gen_Bn'][:-1]) - float(r['Real Gen_Bn'][:-1]):+.2f}%)")
    print("=" * 95)

if __name__ == "__main__":
    run_comparison()
