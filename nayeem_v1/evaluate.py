import os
import zipfile
from pathlib import Path
import numpy as np
from sklearn import metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d


def compute_eer(gt, scores):
    """
    Computes Equal Error Rate (EER) given binary ground truth (1=same, 0=diff)
    and confidence scores (higher = more likely same identity).
    Uses scipy.optimize.brentq interpolation matching ICASSP/CodaBench official challenge script.
    """
    gt = np.asarray(gt, dtype=int)
    scores = np.asarray(scores, dtype=float)

    fpr, tpr, thresholds = metrics.roc_curve(gt, scores)
    fnr = 1.0 - tpr

    # Try exact Brent's root finding
    try:
        f = interp1d(fpr, tpr)
        eer = brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        # Fallback to nearest operating point
        diff = np.abs(fnr - fpr)
        min_idx = np.argmin(diff)
        eer = float(fpr[min_idx] + fnr[min_idx]) / 2.0

    auc = metrics.auc(fpr, tpr)
    return eer, auc


def package_submission(output_dir, zip_path="submission.zip"):
    """
    Creates the required CodaBench submission ZIP file with exact directory hierarchy:
    submission.zip
    ├── no_gender/
    │   ├── sub_score_v4_English_heard.txt
    │   └── sub_score_v4_Bangla_unheard.txt
    └── gender/
        ├── sub_score_v4_English_heard.txt
        └── sub_score_v4_Bangla_unheard.txt
    """
    out_dir = Path(output_dir)
    zip_p = Path(zip_path)

    expected_files = [
        ("no_gender", "sub_score_v4_English_heard.txt"),
        ("no_gender", "sub_score_v4_Bangla_unheard.txt"),
        ("gender", "sub_score_v4_English_heard.txt"),
        ("gender", "sub_score_v4_Bangla_unheard.txt"),
    ]

    for track, filename in expected_files:
        f_path = out_dir / track / filename
        if not f_path.exists():
            raise FileNotFoundError(f"Missing required submission file: {f_path}")

    print(f"[Package] Creating submission archive at: {zip_p}")
    with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zipf:
        for track, filename in expected_files:
            file_to_add = out_dir / track / filename
            arcname = f"{track}/{filename}"
            zipf.write(file_to_add, arcname=arcname)
            print(f"  + Added: {arcname}")

    print(f"[Package] Submission ZIP created successfully! ({zip_p.stat().st_size} bytes)")
    return zip_p
