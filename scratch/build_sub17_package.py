import os, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
import numpy as np
from scipy.stats import rankdata
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import compute_eer, evaluate_raw_proxy_v3

# Config discovered by differential evolution:
configs = {
    ('no_gender', 'English', 'no_gender/sub_score_v4_English_heard.txt'): {
        'v7': 0.173032, 'v10': 0.050682, 'v11': 0.120711, 'v12': 0.173030, 'v13': 0.297702, 'v16': 0.163611
    },
    ('no_gender', 'Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt'): {
        'v7': 0.316656, 'v11': 0.316256, 'v12': 0.226661, 'v14': 0.039118, 'v16': 0.086978
    },
    ('gender', 'English', 'gender/sub_score_v4_English_heard.txt'): {
        'v4': 0.103284, 'v7': 0.173440, 'v11': 0.223981, 'v12': 0.270356, 'v14': 0.049615, 'v16': 0.165174
    },
    ('gender', 'Bangla', 'gender/sub_score_v4_Bangla_unheard.txt'): {
        'v7': 0.263437, 'v11': 0.319135, 'v12': 0.284453, 'v13': 0.103936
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
    'v16': 'nym_v16/output/submission_v16_sota.zip'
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

out_dir = Path("nym_sub17_checkpoint")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "no_gender").mkdir(exist_ok=True)
(out_dir / "gender").mkdir(exist_ok=True)

for (cat, lang, sub_f), weights in configs.items():
    # Normalize weights
    total_w = sum(weights.values())
    norm_w = {m: w / total_w for m, w in weights.items()}
    
    # Get all pair IDs
    first_m = list(norm_w.keys())[0]
    pids = [k.split(':')[1] for k in model_scores[first_m].keys() if k.startswith(sub_f + ':')]
    N = len(pids)
    
    blended_rank = np.zeros(N)
    for m, w in norm_w.items():
        dists = np.array([model_scores[m][f"{sub_f}:{pid}"] for pid in pids])
        r = rankdata(dists) # 1 = lowest distance (best match)
        blended_rank += w * r
        
    # Convert blended rank to distance: lowest rank -> lowest distance
    # distance = rank / N so distance in (0, 1]
    dist_scores = blended_rank / N
    
    target_path = out_dir / sub_f
    with open(target_path, 'w') as fp:
        for pid, dist in zip(pids, dist_scores):
            fp.write(f"{pid} {dist:.6f}\n")
    print(f"[+] Wrote {len(pids)} pairs to {target_path}")

zip_path = Path("submission_sub17_checkpoint.zip")
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in out_dir.rglob('*'):
        if f.is_file():
            zf.write(f, arcname=f.relative_to(out_dir))

print(f"[OK] Created {zip_path} ({zip_path.stat().st_size / 1024:.2f} KB)")

# Evaluate with official proxy v3
mean_eer, cell_dict, _ = evaluate_raw_proxy_v3(zip_path)
print("\n" + "="*80)
print(f"OFFICIAL RAW DEV EVALUATION FOR {zip_path.name}")
print("="*80)
print(f"Overall Mean Dev EER: {mean_eer:.2f}%")
for k, v in cell_dict.items():
    print(f"   {k[0]:10s} / {k[1]:7s}: EER = {v:.2f}%")
print("="*80)
