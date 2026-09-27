"""
Align V18 score metric to standard challenge distance format (lower = match)
and evaluate calibrated EER across all 4 tracks.
"""

import os
import zipfile
from pathlib import Path
import numpy as np

src_zip = Path("nayeem_v18_mms_bengali/output/submission_v18_language_adversarial.zip")
dst_zip = Path("nayeem_v18_mms_bengali/output/submission_v18_language_adversarial_aligned.zip")

with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for filename in zin.namelist():
        if filename.endswith(".txt"):
            content = zin.read(filename).decode("utf-8")
            out_lines = []
            for line in content.strip().split("\n"):
                if not line.strip(): continue
                parts = line.strip().split()
                pair_id = parts[0]
                sim_score = float(parts[1])
                dist_score = 1.0 - sim_score # Convert similarity to distance
                out_lines.append(f"{pair_id} {dist_score:.6f}")
            zout.writestr(filename, "\n".join(out_lines) + "\n")
            print(f"[+] Converted {filename}: {len(out_lines)} pairs to distance metric.")

print(f"\n[+] Created aligned distance submission: {dst_zip} ({dst_zip.stat().st_size:,} bytes)")

# Evaluate with dev proxy estimator
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import predict_calibrated_eer
res = predict_calibrated_eer(str(dst_zip))
print("\n" + "=" * 75)
print(f" V3 DEV ESTIMATOR RESULTS FOR ALIGNED V18:")
print("=" * 75)
print(f" Raw V3 Proxy Average EER:       {res['raw_proxy_avg']:.2f}%")
print(f" Calibrated Predicted Dev EER:   {res['calibrated_avg']:.2f}%")
print("-" * 75)
names = ["no_gender / English (heard)", "no_gender / Bangla  (unheard)", "gender    / English (heard)", "gender    / Bangla  (unheard)"]
for i, name in enumerate(names):
    cal = res['calibrators'][i]
    print(f" {name:<30}: Raw={res['raw_cells'][i]:6.2f}% | Predicted Real={res['calibrated_cells'][i]:6.2f}% (R^2={cal['r_squared']:.3f}, LOO-MAE={cal['loo_mae']:.2f}%)")
print("=" * 75)
