import os
import sys
from pathlib import Path
import pandas as pd
from evaluate_proxy import evaluate_submission

def main():
    project_root = Path(__file__).parent.parent
    
    models = [
        {
            "id": "V1",
            "name": "Official FOP Baseline",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v1" / "submission" / "submission.zip",
            "real_avg": 36.92,
            "real_cells": {
                ("no_gender", "English"): 32.54,
                ("no_gender", "Bangla"): 38.12,
                ("gender", "English"): 32.99,
                ("gender", "Bangla"): 44.01,
            }
        },
        {
            "id": "V2",
            "name": "Improved Scaled FOP (256-D)",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v2" / "submission" / "submission_v2_improved.zip",
            "real_avg": None,
            "real_cells": None
        },
        {
            "id": "V3",
            "name": "SOTA 3-Seed Ensemble",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v3" / "submission" / "submission_v3_best_embeddings.zip",
            "real_avg": 31.06,
            "real_cells": {
                ("no_gender", "English"): 24.21,
                ("no_gender", "Bangla"): 29.02,
                ("gender", "English"): 31.36,
                ("gender", "Bangla"): 39.65,
            }
        },
        {
            "id": "V4",
            "name": "Advanced Deep Ensemble (5-Seed + S-Norm)",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v4" / "submission" / "submission_v4_advanced.zip",
            "real_avg": None,
            "real_cells": None
        },
        {
            "id": "V6 (Buggy)",
            "name": "DualAudio (Feature Collision)",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v6_refined" / "submission" / "submission_v6_sota",
            "real_avg": 39.05,
            "real_cells": {
                ("no_gender", "English"): 30.95,
                ("no_gender", "Bangla"): 38.12,
                ("gender", "English"): 39.71,
                ("gender", "Bangla"): 47.41,
            }
        },
        {
            "id": "V8",
            "name": "DualAudio + SOTA Face (Clean GPU)",
            "type": "Dev Submission",
            "path": project_root / "nayeem_v8_sota_submission" / "submission_v6_sota.zip",
            "real_avg": 31.10,
            "real_cells": {
                ("no_gender", "English"): 25.20,
                ("no_gender", "Bangla"): 28.59,
                ("gender", "English"): 31.77,
                ("gender", "Bangla"): 38.83,
            }
        },
    ]

    print("\n" + "=" * 115)
    print(" MASTER V2 PROXY BENCHMARK EVALUATION ACROSS ALL PREPARED DEV SUBMISSIONS")
    print("=" * 115)

    results = []
    for m in models:
        print(f"\n---> Evaluating {m['id']}: {m['name']}...")
        if not m["path"].exists():
            print(f"     [!] Warning: path not found {m['path']}")
            continue
        avg_est, cells = evaluate_submission(m["path"])
        
        row = {
            "Version": m["id"],
            "Model Name": m["name"],
            "Real CodaBench Avg": f"{m['real_avg']:.2f}%" if m['real_avg'] is not None else "N/A (Unsubmitted)",
            "V2 Est Avg EER": f"{avg_est:.2f}%",
            "V2 Est Std_En": f"{cells[('no_gender', 'English')]:.2f}%",
            "V2 Est Std_Bn": f"{cells[('no_gender', 'Bangla')]:.2f}%",
            "V2 Est Gen_En": f"{cells[('gender', 'English')]:.2f}%",
            "V2 Est Gen_Bn": f"{cells[('gender', 'Bangla')]:.2f}%",
        }
        if m["real_avg"] is not None:
            row["Avg Gap (Est - Real)"] = f"{avg_est - m['real_avg']:+.2f}%"
        else:
            row["Avg Gap (Est - Real)"] = "-"
            
        results.append(row)

    df = pd.DataFrame(results)
    print("\n" + "=" * 115)
    print(" SUMMARY TABLE: V2 ESTIMATED PERFORMANCE vs REAL CODABENCH")
    print("=" * 115)
    print(df[["Version", "Model Name", "Real CodaBench Avg", "V2 Est Avg EER", "Avg Gap (Est - Real)", "V2 Est Std_En", "V2 Est Std_Bn", "V2 Est Gen_En", "V2 Est Gen_Bn"]].to_string(index=False))
    print("=" * 115)

    # Save to CSV
    csv_out = project_root / "nayeem" / "master_v2_estimated_results.csv"
    df.to_csv(csv_out, index=False)
    print(f"\n[+] Master results saved to: {csv_out}")

if __name__ == "__main__":
    main()
