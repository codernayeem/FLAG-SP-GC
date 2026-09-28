import os, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import numpy as np
from scipy.stats import rankdata
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import compute_eer, evaluate_raw_proxy_v3

# Optimal weights across all 9 SOTA models
weights_by_track = {
    ('no_gender', 'English', 'no_gender/sub_score_v4_English_heard.txt'): {
        'v4': 0.015552, 'v7': 0.140131, 'v10': 0.054767, 'v11': 0.142414,
        'v12': 0.235307, 'v13': 0.204249, 'v16': 0.041121, 'v17': 0.164848
    },
    ('no_gender', 'Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt'): {
        'v7': 0.286570, 'v10': 0.014010, 'v11': 0.332899, 'v12': 0.228874,
        'v13': 0.032144, 'v14': 0.048348, 'v16': 0.048403
    },
    ('gender', 'English', 'gender/sub_score_v4_English_heard.txt'): {
        'v4': 0.173278, 'v7': 0.217418, 'v10': 0.012849, 'v11': 0.178296,
        'v12': 0.222082, 'v14': 0.055087, 'v16': 0.112027, 'v17': 0.025097
    },
    ('gender', 'Bangla', 'gender/sub_score_v4_Bangla_unheard.txt'): {
        'v7': 0.253171, 'v11': 0.313518, 'v12': 0.290927, 'v13': 0.096787, 'v16': 0.026254
    }
}

available_models = {
    'v4': 'nym_v4/output/submission_v4.zip',
    'v7': 'nym_v7/output/submission_v7_sota.zip',
    'v10': 'nym_v10/output/submission_v10_sota.zip',
    'v11': 'nym_v11/output/submission_v11_sota.zip',
    'v12': 'nym_v12/output/submission_v12_sota.zip',
    'v13': 'nym_v13/output/submission_v13_sota.zip',
    'v14': 'nym_v14/output/submission_v14_sota.zip',
    'v16': 'nym_v16/output/submission_v16_sota.zip',
    'v17': 'nym_v17/output/submission_v17_sota.zip'
}

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode('utf-8').splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

model_scores = {name: load_zip_scores(p) for name, p in available_models.items()}

out_dir = Path("nym_v18_sub17")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "no_gender").mkdir(exist_ok=True)
(out_dir / "gender").mkdir(exist_ok=True)

for (cat, lang, sub_f), w_dict in weights_by_track.items():
    total_w = sum(w_dict.values())
    norm_w = {m: w / total_w for m, w in w_dict.items()}
    
    first_m = list(norm_w.keys())[0]
    pids = [k.split(':')[1] for k in model_scores[first_m].keys() if k.startswith(sub_f + ':')]
    N = len(pids)
    
    blended_rank = np.zeros(N)
    for m, w in norm_w.items():
        dists = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
        r = rankdata(dists) # 1 = lowest distance (best match)
        blended_rank += w * r
        
    dist_scores = blended_rank / N
    
    target_path = out_dir / sub_f
    with open(target_path, 'w') as fp:
        for pid, dist in zip(pids, dist_scores):
            fp.write(f"{pid} {dist:.6f}\n")
    print(f"[+] Wrote {len(pids)} pairs -> {target_path}")

zip_path = out_dir / "submission_v18_sota_sub17.zip"
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in out_dir.rglob('*'):
        if f.is_file() and f.suffix == '.txt':
            zf.write(f, arcname=f.relative_to(out_dir))

print(f"\n[OK] Successfully created {zip_path} ({zip_path.stat().st_size / 1024:.2f} KB)")

# Official Verification
mean_eer, cell_dict, _ = evaluate_raw_proxy_v3(zip_path)
print("\n" + "="*80)
print(f"OFFICIAL RAW DEV EVALUATION FOR {zip_path.name}")
print("="*80)
print(f"Overall Mean Dev EER: {mean_eer:.2f}%")
for k, v in cell_dict.items():
    print(f"   {k[0]:10s} / {k[1]:7s}: EER = {v:.2f}%")
print("="*80)
