import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

def compute_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return float(eer)

def read_zip_scores(zpath):
    scores = {}
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if name.endswith('.txt'):
                lines = zf.read(name).decode('utf-8').strip().split('\n')
                for l in lines:
                    if l.strip():
                        p, sc = l.strip().split()
                        scores[f"{name}:{p}"] = float(sc)
    return scores

v13_scores = read_zip_scores('nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip')
v14_scores = read_zip_scores('nayeem_v14_external_vox2/output/submission_v14_external_vox2.zip')

print(f"Loaded V13 ({len(v13_scores)} pairs) and V14 ({len(v14_scores)} pairs)")

tasks = [
    ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
    ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt"),
]

gt_base = Path("dev_estimated_ground_truth_v3/ground_truth")

for w in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
    eers = []
    for track, lang, cond, mem, gt_file in tasks:
        with open(gt_base / gt_file) as f:
            lines = [l.strip().split() for l in f if l.strip()]
        
        y_true = np.array([int(l[1]) for l in lines])
        pairs = [l[0] for l in lines]
        
        s13 = np.array([v13_scores[f"{mem}:{p}"] for p in pairs])
        s14 = np.array([v14_scores[f"{mem}:{p}"] for p in pairs])
        
        r13 = rankdata(s13) / len(s13)
        r14 = rankdata(s14) / len(s14)
        
        blended_ranks = (1.0 - w) * r13 + w * r14
        eer = compute_eer(y_true, blended_ranks)
        eers.append(eer)
        
    print(f"Weight V14 = {w:4.2f} -> Raw Avg EER: {np.mean(eers)*100:5.2f}% (Std_En: {eers[0]*100:4.2f}%, Std_Bn: {eers[1]*100:4.2f}%, Gen_En: {eers[2]*100:4.2f}%, Gen_Bn: {eers[3]*100:4.2f}%)")
