import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(gt, scores):
    """
    Computes Equal Error Rate (EER) matching official ICASSP/CodaBench challenge logic.
    Scores are negated (-scores) as per challenge/eval_submission.py:
    fpr, tpr, thresholds = metrics.roc_curve(gt, -score)
    eer = brentq(lambda x : 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    """
    gt = np.asarray(gt, dtype=int)
    scores = np.asarray(scores, dtype=float)

    fpr, tpr, _ = metrics.roc_curve(gt, -scores)
    fnr = 1.0 - tpr

    try:
        f = interp1d(fpr, tpr)
        eer = brentq(lambda x: 1.0 - x - f(x), 0.0, 1.0)
    except Exception:
        diff = np.abs(fnr - fpr)
        min_idx = np.argmin(diff)
        eer = float(fpr[min_idx] + fnr[min_idx]) / 2.0

    return eer

def load_submission_dict(target_path, member):
    """Loads scores from a zip archive or a local directory."""
    target = Path(target_path)
    res = {}
    if target.is_file() and target.suffix == ".zip":
        with zipfile.ZipFile(target) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"Missing {member} in {target}")
            lines = zf.read(member).decode('utf-8').strip().split('\n')
            for l in lines:
                if not l.strip(): continue
                p = l.strip().split()
                res[p[0]] = float(p[1])
    elif target.is_dir():
        fpath = target / member
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}")
        with open(fpath) as fp:
            for l in fp:
                if not l.strip(): continue
                p = l.strip().split()
                res[p[0]] = float(p[1])
    else:
        raise ValueError(f"Invalid target: {target}")
    return res

def evaluate_submission(sub_path, gt_dir=None):
    if gt_dir is None:
        gt_dir = Path(__file__).parent / "ground_truth"
    else:
        gt_dir = Path(gt_dir)

    tracks = [
        ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", gt_dir / "no_gender" / "English_test.txt"),
        ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "no_gender" / "Bangla_test.txt"),
        ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", gt_dir / "gender" / "English_test.txt"),
        ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", gt_dir / "gender" / "Bangla_test.txt"),
    ]

    results = []
    print("\n" + "=" * 75)
    print(f" EVALUATING PROXY PERFORMANCE: {sub_path}")
    print("=" * 75)

    eers = []
    cell_dict = {}

    for track, lang, cond, member, gt_file in tracks:
        # Load ground truth
        ref_keys = []
        gt_labels = []
        with open(gt_file) as fp:
            for l in fp:
                if not l.strip(): continue
                parts = l.strip().split()
                ref_keys.append(parts[0])
                gt_labels.append(int(parts[1]))

        # Load submitted scores
        sub_scores_map = load_submission_dict(sub_path, member)
        scores = np.array([sub_scores_map[k] for k in ref_keys])

        eer = compute_eer(gt_labels, scores) * 100.0
        eers.append(eer)
        cell_dict[(track, lang)] = eer

        results.append({
            "Track": track,
            "Test language": lang,
            "Condition": cond,
            "Trials": len(ref_keys),
            "Targets": int(sum(gt_labels)),
            "Estimated EER (%)": f"{eer:.2f}"
        })

    avg_eer = np.mean(eers)
    print(f"\nAverage EER: {avg_eer:.2f} %\n")
    print("Per-cell EER (%):")
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))

    # Language transfer breakdown
    ng_heard = cell_dict[("no_gender", "English")]
    ng_unheard = cell_dict[("no_gender", "Bangla")]
    g_heard = cell_dict[("gender", "English")]
    g_unheard = cell_dict[("gender", "Bangla")]

    print("\nLanguage transfer (heard vs unheard):")
    lt_df = pd.DataFrame([
        {"Track": "no_gender", "heard": f"{ng_heard:.2f}", "unheard": f"{ng_unheard:.2f}", "gap": f"+{ng_unheard - ng_heard:.2f}"},
        {"Track": "gender", "heard": f"{g_heard:.2f}", "unheard": f"{g_unheard:.2f}", "gap": f"+{g_unheard - g_heard:.2f}"}
    ])
    print(lt_df.to_string(index=False))
    print("=" * 75)

    return avg_eer, cell_dict

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_proxy.py <path_to_submission.zip_or_dir>")
        sys.exit(1)
    evaluate_submission(sys.argv[1])
