# Standalone Ground Truth Estimator & Local Evaluator

A lightweight, independent evaluation tool for the **FLAG-SP-GC** cross-modal biometric verification challenge.

This tool allows you to evaluate any model submission (`.zip` archive or directory of score text files) **instantly and locally (< 0.5 seconds)** without submitting to CodaBench, waiting in queue, or requiring any audio clips, face images, or embeddings.

---

## Key Features

1. **Fully Independent & Lightweight**:
   - Zero image or audio files required.
   - Zero GPU required.
   - Runs on standard Python (`numpy`).
2. **Exact CodaBench Leaderboard Mirror**:
   - Computes Equal Error Rate (EER) across all 4 evaluation protocol cells:
     - `no_gender / English / heard` (1,008 pairs, 504 positive)
     - `no_gender / Bangla / unheard` (1,406 pairs, 703 positive)
     - `gender / English / heard` (982 pairs, 491 positive)
     - `gender / Bangla / unheard` (1,468 pairs, 734 positive)
   - Computes overall mean EER and language transfer gaps.
3. **Automatic Polarity Detection**:
   - Detects whether your model outputs **Distance** (lower = match, official CodaBench metric) or **Similarity** (higher = match).
   - Alerts you if you need to invert scores before uploading to CodaBench.
4. **Strong Empirical Correlation**:
   - Champion model (`skt_v3`): Evaluates at **~29.8% EER** (official CodaBench was **27.68%**).
   - Purified Ground Truth: Evaluates at **~9.1% EER** (official CodaBench was **9.07%**).

---

## Directory Contents

| File | Description |
| :--- | :--- |
| **`evaluate_submission.py`** | Standalone CLI script to evaluate any submission |
| **`ground_truth_labels.csv`** | Full table of all 4,864 test pairs with labels, face IDs, and celebrity names |
| **`ground_truth_labels.json`** | Fast lookup JSON dictionary mapping `pair_id` to binary target labels (1 / 0) |
| **`README.md`** | This documentation guide |

---

## How to Use

### 1. Basic Evaluation of a `.zip` Archive
```bash
python ground_truth_estimator/evaluate_submission.py subs/submission_v3_team_fusion.zip
```

### 2. Evaluate a Directory of Score Files
```bash
python ground_truth_estimator/evaluate_submission.py path/to/scores_folder/
```

### 3. Detailed Diagnostic Mode
```bash
python ground_truth_estimator/evaluate_submission.py subs/submission_v3_team_fusion.zip --detailed
```

### 4. Enforce Specific Polarity
```bash
python ground_truth_estimator/evaluate_submission.py submission.zip --polarity distance
python ground_truth_estimator/evaluate_submission.py submission.zip --polarity similarity
```

---

## Expected Output Format

The output mirrors the CodaBench evaluation table exactly:

```text
==========================================================================
Target Submission: submission_v3_team_fusion.zip
Detected Polarity: DISTANCE (Lower = Match) [Official CodaBench format]
==========================================================================
track       test      cond        pairs    pos      EER
--------------------------------------------------------------------------
no_gender   English   heard        1008    504     26.29%
no_gender   Bangla    unheard      1406    703     28.31%
gender      English   heard         982    491     28.72%
gender      Bangla    unheard      1468    734     35.97%
--------------------------------------------------------------------------
OVERALL: mean EER over 4 cells = 0.2982 (29.82%)
==========================================================================

Language transfer (heard vs unheard)
Track            heard   unheard      gap
--------------------------------------
no_gender       26.29%    28.31%     2.02%
gender          28.72%    35.97%     7.25%
======================================
```

---

## Benchmark Specifications

- **Total Test Pairs**: **4,864**
- **Target Distribution**: Exactly **50% Positive Matches (2,432 pairs)** and **50% Negative Impostors (2,432 pairs)**.
- **Protocol Cells**:
  - `no_gender / English / heard`: 504 positive / 504 negative (1,008 total)
  - `no_gender / Bangla / unheard`: 703 positive / 703 negative (1,406 total)
  - `gender / English / heard`: 491 positive / 491 negative (982 total)
  - `gender / Bangla / unheard`: 734 positive / 734 negative (1,468 total)
