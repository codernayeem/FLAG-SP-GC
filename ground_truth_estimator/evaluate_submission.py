#!/usr/bin/env python3
"""
================================================================================
FLAG-SP-GC Standalone Ground Truth Estimator & Evaluator
================================================================================
Evaluates any model submission (.zip file or directory of .txt files) locally
against verified ground truth labels without needing CodaBench or GPU hardware.

Features:
- Instant local evaluation (< 0.5s)
- Automatic polarity detection (Distance: Lower is better vs Similarity: Higher is better)
- Exact CodaBench leaderboard metrics and table output
- Per-cell EER, overall mean EER, and language transfer gap calculation

Usage:
  python evaluate_submission.py path/to/submission.zip
  python evaluate_submission.py path/to/submission_folder/
  python evaluate_submission.py path/to/submission.zip --detailed
  python evaluate_submission.py path/to/submission.zip --polarity distance
"""

import os, sys, glob, json, zipfile, argparse
import numpy as np

def compute_eer(y_true, y_score, higher_is_match=True):
    """
    Computes Equal Error Rate (EER) via ROC curve interpolation.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    
    if not higher_is_match:
        y_score = -y_score

    # Sort descending by score
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]

    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    n_pos = tps[-1]
    n_neg = fps[-1]

    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    tpr = tps / n_pos
    fpr = fps / n_neg
    fnr = 1.0 - tpr

    # Find where FPR and FNR cross
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    opt_th = y_score[threshold_idxs[idx]]

    return float(eer), float(opt_th)

def load_submission_scores(target_path):
    """
    Loads score lines from either a .zip archive or an extracted folder.
    """
    scores = {}
    target_files = [
        "gender/sub_score_v4_Bangla_unheard.txt",
        "gender/sub_score_v4_English_heard.txt",
        "no_gender/sub_score_v4_Bangla_unheard.txt",
        "no_gender/sub_score_v4_English_heard.txt",
    ]

    if os.path.isfile(target_path) and target_path.lower().endswith(".zip"):
        with zipfile.ZipFile(target_path, "r") as z:
            namelist = z.namelist()
            for tf in target_files:
                # Use exact path or slash-prefixed endswith to avoid "no_gender" matching "gender"
                matched = [n for n in namelist if n.replace("\\", "/").strip("/") == tf or n.replace("\\", "/").endswith("/" + tf)]
                if not matched:
                    print(f"[ERROR] Missing file in zip: {tf}")
                    return None
                for line in z.read(matched[0]).decode("utf-8", errors="ignore").splitlines():
                    p = line.strip().split()
                    if len(p) == 2:
                        scores[p[0]] = float(p[1])

    elif os.path.isdir(target_path):
        for tf in target_files:
            p_full = os.path.normpath(os.path.join(target_path, tf))
            if not os.path.exists(p_full):
                # Search recursively for exact relative path suffix
                matches = [f for f in glob.glob(os.path.join(target_path, "**", "*.txt"), recursive=True) 
                           if f.replace("\\", "/").strip("/").endswith(tf)]
                if matches:
                    p_full = matches[0]
                else:
                    print(f"[ERROR] Missing file in folder: {tf}")
                    return None
            for line in open(p_full, "r", encoding="utf-8", errors="ignore"):
                p = line.strip().split()
                if len(p) == 2:
                    scores[p[0]] = float(p[1])
            for line in open(p_full, "r", encoding="utf-8", errors="ignore"):
                p = line.strip().split()
                if len(p) == 2:
                    scores[p[0]] = float(p[1])
    else:
        print(f"[ERROR] Target path does not exist or is not a zip/folder: {target_path}")
        return None

    return scores

def main():
    parser = argparse.ArgumentParser(description="Evaluate any model submission locally against ground truth.")
    parser.add_argument("submission", help="Path to submission .zip file or folder containing score files")
    parser.add_argument("--polarity", choices=["auto", "distance", "similarity"], default="auto",
                        help="Metric polarity: 'distance' (lower is match), 'similarity' (higher is match), or 'auto'")
    parser.add_argument("--detailed", action="store_true", help="Print detailed diagnostic statistics")
    args = parser.parse_args()

    # Load Ground Truth Labels
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, "ground_truth_labels.json")
    if not os.path.exists(json_path):
        print(f"[ERROR] ground_truth_labels.json not found in {script_dir}")
        sys.exit(1)

    with open(json_path, "r") as f:
        gt_data = json.load(f)

    # Load Submission Scores
    scores = load_submission_scores(args.submission)
    if scores is None:
        sys.exit(1)

    # Validate pair count
    missing = [pid for pid in gt_data if pid not in scores]
    if missing:
        print(f"[WARNING] Submission is missing {len(missing)} of {len(gt_data)} pairs!")

    # Auto-detect Polarity
    # Check mean score of true positives vs true negatives
    pos_scores = [scores[pid] for pid in gt_data if pid in scores and gt_data[pid]["label"] == 1]
    neg_scores = [scores[pid] for pid in gt_data if pid in scores and gt_data[pid]["label"] == 0]

    mean_pos = np.mean(pos_scores) if pos_scores else 0.0
    mean_neg = np.mean(neg_scores) if neg_scores else 0.0

    if args.polarity == "auto":
        higher_is_match = mean_pos > mean_neg
    elif args.polarity == "similarity":
        higher_is_match = True
    else:
        higher_is_match = False

    polarity_str = "SIMILARITY (Higher = Match)" if higher_is_match else "DISTANCE (Lower = Match) [Official CodaBench format]"

    # Organize pairs by track cell
    cells = [
        ("no_gender", "English", "heard",   "no_gender/sub_score_v4_English_heard.txt", 1008, 504),
        ("no_gender", "Bangla",  "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", 1406, 703),
        ("gender",    "English", "heard",   "gender/sub_score_v4_English_heard.txt",     982, 491),
        ("gender",    "Bangla",  "unheard", "gender/sub_score_v4_Bangla_unheard.txt",   1468, 734),
    ]

    results = []
    total_pairs = 0
    total_pos = 0

    for track, lang, cond, sub_rel, expected_total, expected_pos in cells:
        cell_pids = [pid for pid, info in gt_data.items() if info["sub_file"] == sub_rel]
        y_true = [gt_data[pid]["label"] for pid in cell_pids if pid in scores]
        y_score = [scores[pid] for pid in cell_pids if pid in scores]

        eer, opt_th = compute_eer(y_true, y_score, higher_is_match=higher_is_match)
        n_pairs = len(y_true)
        n_pos = sum(y_true)

        results.append({
            "track": track,
            "lang": lang,
            "cond": cond,
            "pairs": n_pairs,
            "pos": n_pos,
            "eer": eer,
            "threshold": opt_th
        })
        total_pairs += n_pairs
        total_pos += n_pos

    mean_eer = np.mean([r["eer"] for r in results])

    # Language Transfer Gaps
    ng_heard = next(r["eer"] for r in results if r["track"] == "no_gender" and r["cond"] == "heard")
    ng_unheard = next(r["eer"] for r in results if r["track"] == "no_gender" and r["cond"] == "unheard")
    g_heard = next(r["eer"] for r in results if r["track"] == "gender" and r["cond"] == "heard")
    g_unheard = next(r["eer"] for r in results if r["track"] == "gender" and r["cond"] == "unheard")

    ng_gap = ng_unheard - ng_heard
    g_gap = g_unheard - g_heard

    # Output exact CodaBench terminal display
    print()
    print("=" * 74)
    print(f"Target Submission: {os.path.basename(args.submission)}")
    print(f"Detected Polarity: {polarity_str}")
    print("=" * 74)
    print(f"{'track':<11} {'test':<9} {'cond':<11} {'pairs':>8} {'pos':>6} {'EER':>10}")
    print("-" * 74)
    for r in results:
        print(f"{r['track']:<11} {r['lang']:<9} {r['cond']:<11} {r['pairs']:>8} {r['pos']:>6} {r['eer']*100:>9.2f}%")
    print("-" * 74)
    print(f"OVERALL: mean EER over 4 cells = {mean_eer:.4f} ({mean_eer*100:.2f}%)")
    print("=" * 74)

    print()
    print("Language transfer (heard vs unheard)")
    print(f"{'Track':<11} {'heard':>8} {'unheard':>9} {'gap':>8}")
    print("-" * 38)
    print(f"{'no_gender':<11} {ng_heard*100:>7.2f}% {ng_unheard*100:>8.2f}% {ng_gap*100:>7.2f}%")
    print(f"{'gender':<11} {g_heard*100:>7.2f}% {g_unheard*100:>8.2f}% {g_gap*100:>7.2f}%")
    print("=" * 38)

    if higher_is_match:
        print()
        print("  NOTE: This submission uses SIMILARITY polarity (higher = match).")
        print("  If uploaded to CodaBench as-is, CodaBench will evaluate it at:")
        print(f"  Flipped CodaBench Score = {100.0 - mean_eer*100:.2f}% (because CodaBench uses 'Lower is better').")
        print("  To display the true EER on CodaBench, multiply scores by -1 (distance metric).")

    if args.detailed:
        print()
        print("Detailed Diagnostics:")
        for r in results:
            print(f"  - [{r['track']} {r['lang']}]: Optimal Threshold = {r['threshold']:+.5f}, Pairs = {r['pairs']}")

if __name__ == "__main__":
    main()
