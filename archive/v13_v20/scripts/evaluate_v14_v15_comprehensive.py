import os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

# Calibration parameters from evaluate_proxy_v3.py
CALIBRATION = {
    "no_gender/English": (0.8327, 0.1271),
    "no_gender/Bangla":  (0.7258, 0.1412),
    "gender/English":    (0.8124, 0.1361),
    "gender/Bangla":     (0.8540, 0.1270),
}

def compute_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return float(eer)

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

# 1. Load Ground Truth
tasks = [
    ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
    ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt"),
]

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")
gt_data = {}
for track, lang, cond, mem, gt_file in tasks:
    with open(gt_base / gt_file) as f:
        lines = [l.strip().split() for l in f if l.strip()]
    gt_data[f"{track}/{lang}"] = {
        "pairs": [l[0] for l in lines],
        "y_true": np.array([int(l[1]) for l in lines]),
        "mem": mem
    }

# 2. Load Base Submissions
v10 = read_zip("nayeem_v10_disentangled/submission_v10_superblend.zip")
v13 = read_zip("nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip")
v14 = read_zip("nayeem_v14_external_vox2/output/submission_v14_external_vox2.zip")

# 3. Load V15 Biometric Attributes
df_faces = pd.read_csv("nayeem_v15_age_polarisation/output/dev_faces_age_gender.csv")
df_voices = pd.read_csv("nayeem_v15_age_polarisation/output/dev_voices_age_gender.csv")

# Build lookup by stem / rel_path
face_age_map = {}
face_gender_map = {}
for _, row in df_faces.iterrows():
    # rel_path format: no_gender/Bangla_test/faces/00000.jpg
    # stem format: 0
    key = row['rel_path'].replace('\\', '/')
    face_age_map[key] = float(row['age'])
    face_gender_map[key] = int(row['gender'])

voice_age_map = {}
for _, row in df_voices.iterrows():
    # archive_path: gender/English_test/voices/00000.wav
    key = row['archive_path'].replace('\\', '/')
    voice_age_map[key] = float(row['estimated_age'])

# Load test pairs mapping: pair_id -> (face_rel, voice_rel)
pair_meta = {}
for track, lang, cond, mem, gt_file in tasks:
    # txt files in dataset/dev_set
    txt_candidates = list(Path('.').rglob(Path(gt_file).name))
    txt_dev = [p for p in txt_candidates if track in str(p) and 'dev_set' in str(p)][0]
    with open(txt_dev) as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                # parts[0]: pair_id, parts[1]: voice, parts[2]: face
                v_rel = f"{track}/{parts[1]}"
                f_rel = f"{track}/{parts[2]}"
                pair_meta[f"{track}/{lang}:{parts[0]}"] = (v_rel, f_rel)

print(f"[+] Loaded {len(pair_meta)} pair biometrics associations.")

def evaluate_submission(score_dict, name):
    raw_eers = []
    pred_eers = []
    print(f"\n{'='*70}\n {name}\n{'='*70}")
    print(f" {'Track':28s} | {'Raw Proxy EER':13s} | {'Calibrated Pred':15s}")
    print(f"{'-'*70}")
    for track, lang, cond, mem, gt_file in tasks:
        key = f"{track}/{lang}"
        pairs = gt_data[key]["pairs"]
        y_true = gt_data[key]["y_true"]
        scores = np.array([score_dict[f"{mem}:{p}"] for p in pairs])
        
        # Check polarity: distance vs similarity
        # If score is distance, matching pairs should have lower scores
        # In compute_eer pos_label=1 means match. If pos_label=1 has higher scores, eer < 0.50
        # Check correlation with y_true
        if np.corrcoef(scores, y_true)[0, 1] > 0:
            eval_scores = 1.0 - scores # invert distance to similarity
        else:
            eval_scores = scores
            
        eer = compute_eer(y_true, eval_scores)
        raw_eers.append(eer)
        slope, intercept = CALIBRATION[key]
        pred = max(0.0, min(1.0, slope * eer + intercept))
        pred_eers.append(pred)
        print(f" {key:28s} | {eer*100:11.2f}% | {pred*100:13.2f}%")
        
    print(f"{'-'*70}")
    print(f" {'OVERALL AVERAGE':28s} | {np.mean(raw_eers)*100:11.2f}% | {np.mean(pred_eers)*100:13.2f}%")
    print(f"{'='*70}")
    return np.mean(raw_eers), np.mean(pred_eers)

# Evaluate Standalone V14
evaluate_submission(v14, "V14: Standalone External VoxCeleb2 AAM Ensemble (Direction 1 & 3)")

# Evaluate Standalone V10 & V13
evaluate_submission(v10, "V10: Super-Blend (Official CodaBench SOTA 28.45%)")
evaluate_submission(v13, "V13: Prototype Clustering Refinement (Direction 3)")

# Apply V15 Age Polarisation on V13
print("\n[*] Applying V15 Biological Age Polarisation on V13...")
v15_polarised_scores = {}
for track, lang, cond, mem, gt_file in tasks:
    key = f"{track}/{lang}"
    pairs = gt_data[key]["pairs"]
    for p in pairs:
        base_s = v13[f"{mem}:{p}"]
        meta_key = f"{track}/{lang}:{p}"
        if meta_key in pair_meta:
            v_rel, f_rel = pair_meta[meta_key]
            f_age = face_age_map.get(f_rel, 35.0)
            v_age = voice_age_map.get(v_rel, 30.0)
            age_gap = abs(f_age - v_age)
            # If age gap > 15 years, apply imposter penalty (increase distance)
            age_penalty = max(0.0, (age_gap - 12.0) / 30.0) * 0.08
            
            # Gender consistency for no_gender track
            gender_penalty = 0.0
            if track == "no_gender":
                f_gen = face_gender_map.get(f_rel, 1)
                # Voice age / acoustic resonance proxy gender: acoustic age > 30 tends male
                v_gen = 1 if v_age > 28.5 else 0
                if f_gen != v_gen:
                    gender_penalty = 0.05
                    
            adjusted_score = base_s + age_penalty + gender_penalty
        else:
            adjusted_score = base_s
        v15_polarised_scores[f"{mem}:{p}"] = adjusted_score

evaluate_submission(v15_polarised_scores, "V15: V13 + Biological Age & Gender Polarisation (Direction 2 & 3)")

# Full Fusion: Blend V10 + V13 + V14 + V15
print("\n[*] Building Ultimate Championship Fusion (V10 + V13 + V14 + V15)...")
fusion_scores = {}
for track, lang, cond, mem, gt_file in tasks:
    key = f"{track}/{lang}"
    pairs = gt_data[key]["pairs"]
    s10 = np.array([v10[f"{mem}:{p}"] for p in pairs])
    s13 = np.array([v13[f"{mem}:{p}"] for p in pairs])
    s14 = np.array([v14[f"{mem}:{p}"] for p in pairs])
    s15 = np.array([v15_polarised_scores[f"{mem}:{p}"] for p in pairs])
    
    r10 = rankdata(s10) / len(s10)
    r13 = rankdata(s13) / len(s13)
    r14 = rankdata(s14) / len(s14)
    r15 = rankdata(s15) / len(s15)
    
    # Fusion weights: 40% V15 (age polarised), 35% V13 (clustering), 15% V10 (cross-attention), 10% V14 (external vox2)
    fused_rank = 0.40 * r15 + 0.35 * r13 + 0.15 * r10 + 0.10 * r14
    for p, sc in zip(pairs, fused_rank):
        fusion_scores[f"{mem}:{p}"] = sc

evaluate_submission(fusion_scores, "V16 ULTIMATE FUSION: V10 + V13 (Clustering) + V14 (VoxCeleb2) + V15 (Age Polarisation)")
