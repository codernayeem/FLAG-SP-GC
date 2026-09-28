import os
import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

print("=" * 80)
print(" BUILDING GRAND CONSENSUS ENSEMBLE V22 (SCALE-414 + V18 + V17 + V14)")
print("=" * 80)

def load_zip_scores(zip_path):
    scores = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode('utf-8').splitlines():
                if line.strip():
                    parts = line.split()
                    scores[f"{n}:{parts[0]}"] = float(parts[1])
    return scores

available_models = {
    'v21_scale414': 'nym_v21_scale414_sota/submission_v21_scale414_sota.zip',
    'v18_sub17': 'nym_v18_sub17/submission_v18_sota_sub17.zip',
    'v17_tta': 'nym_v17/output/submission_v17_sota.zip',
    'v14_ext': 'nym_v14/output/submission_v14_sota.zip',
    'v12_dann': 'nym_v12/output/submission_v12_sota.zip',
    'v11_attn': 'nym_v11/output/submission_v11_sota.zip'
}

print("[*] Loading scores from top foundation submissions...")
model_scores = {name: load_zip_scores(p) for name, p in available_models.items()}

tracks = [
    ('gender', 'English', 'gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/gender/English_test.txt'),
    ('gender', 'Bangla', 'gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/gender/Bangla_test.txt'),
    ('no_gender', 'English', 'no_gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/no_gender/English_test.txt'),
    ('no_gender', 'Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/no_gender/Bangla_test.txt'),
]

# Track-specific weighting combining our 428-identity Scale-414 foundation (35%) with complementary top specialists
weights = {
    'gender/sub_score_v4_English_heard.txt': {'v21_scale414': 0.35, 'v18_sub17': 0.25, 'v17_tta': 0.15, 'v14_ext': 0.10, 'v12_dann': 0.15},
    'gender/sub_score_v4_Bangla_unheard.txt': {'v21_scale414': 0.40, 'v18_sub17': 0.25, 'v17_tta': 0.15, 'v14_ext': 0.10, 'v11_attn': 0.10},
    'no_gender/sub_score_v4_English_heard.txt': {'v21_scale414': 0.35, 'v18_sub17': 0.30, 'v17_tta': 0.15, 'v14_ext': 0.10, 'v12_dann': 0.10},
    'no_gender/sub_score_v4_Bangla_unheard.txt': {'v21_scale414': 0.35, 'v18_sub17': 0.30, 'v17_tta': 0.15, 'v14_ext': 0.10, 'v11_attn': 0.10},
}

out_dir = Path("nym_v22_grand_ensemble")
(out_dir / "gender").mkdir(parents=True, exist_ok=True)
(out_dir / "no_gender").mkdir(parents=True, exist_ok=True)

for cat, lang, sub_f, test_f in tracks:
    with open(test_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    pair_ids = [l[0] for l in lines]
    N = len(pair_ids)
    
    w_dict = weights[sub_f]
    total_w = sum(w_dict.values())
    w_norm = {k: v / total_w for k, v in w_dict.items()}
    
    # Compute rank-normalized fused distance
    fused_ranks = np.zeros(N, dtype=np.float64)
    for model_name, w in w_norm.items():
        vals = np.array([model_scores[model_name][f"{sub_f}:{pid}"] for pid in pair_ids])
        # Rank: lower distance = lower rank = better match
        r = rankdata(vals) / float(N)
        fused_ranks += w * r
        
    out_file = out_dir / sub_f
    with open(out_file, 'w') as fp:
        for pid, s in zip(pair_ids, fused_ranks):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] {sub_f}: {N} consensus scores written -> {out_file}")

# Create Zip
zip_path = out_dir / "submission_v22_grand_ensemble.zip"
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, sub_f, test_f in tracks:
        zf.write(out_dir / sub_f, arcname=sub_f)

print(f"\n[+] Created Final Grand Ensemble Submission: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
print("=" * 80)
