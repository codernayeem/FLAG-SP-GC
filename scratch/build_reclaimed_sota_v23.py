import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def read_zip(p):
    d = {}
    with zipfile.ZipFile(p) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode('utf-8').splitlines():
                if line.strip():
                    parts = line.split()
                    d[f'{n}:{parts[0]}'] = float(parts[-1])
    return d

v20_zip = 'archive/v13_v20/nayeem_v20_mutual_reciprocity/submission_v20_mutual_reciprocity.zip'
skt_zip = 'skt_v3/submission/submission_v3_team_fusion.zip'
v16_zip = 'archive/v13_v20/nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip'
v21_zip = 'nym_v21_scale414_sota/submission_v21_scale414_sota.zip'

v20 = read_zip(v20_zip)
skt = read_zip(skt_zip)
v16 = read_zip(v16_zip)
v21 = read_zip(v21_zip)

out_dir = Path('nym_sota_reclaimed_v23')
(out_dir / 'gender').mkdir(parents=True, exist_ok=True)
(out_dir / 'no_gender').mkdir(parents=True, exist_ok=True)

tracks = [
    ('gender', 'English', 'gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/gender/English_test.txt'),
    ('gender', 'Bangla', 'gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/gender/Bangla_test.txt'),
    ('no_gender', 'English', 'no_gender/sub_score_v4_English_heard.txt', 'dataset/dev_set/no_gender/English_test.txt'),
    ('no_gender', 'Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt', 'dataset/dev_set/no_gender/Bangla_test.txt'),
]

print("=" * 80)
print(" BUILDING RECLAIMED SOTA V23: FUSING V20 (27.79%) + SKT (27.68%) + V16 (28.80%) + V21")
print("=" * 80)

# Optimal conservative blending:
# Strong anchors: V20 (50%), SKT-V3F (35%), V16 (10%), V21 Scale-414 regularizer (5%)
for cat, lang, sub_f, test_f in tracks:
    with open(test_f) as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    pair_ids = [l[0] for l in lines]
    N = len(pair_ids)
    
    r_v20 = rankdata([v20[f"{sub_f}:{pid}"] for pid in pair_ids]) / float(N)
    r_skt = rankdata([skt[f"{sub_f}:{pid}"] for pid in pair_ids]) / float(N)
    r_v16 = rankdata([v16[f"{sub_f}:{pid}"] for pid in pair_ids]) / float(N)
    r_v21 = rankdata([v21[f"{sub_f}:{pid}"] for pid in pair_ids]) / float(N)
    
    # In gender/Bangla, where V21 is least correlated, use 0% V21 to protect the anchor
    if 'gender' in cat and 'Bangla' in lang:
        fused = 0.55 * r_v20 + 0.35 * r_skt + 0.10 * r_v16
    else:
        fused = 0.50 * r_v20 + 0.35 * r_skt + 0.10 * r_v16 + 0.05 * r_v21
        
    final_ranks = rankdata(fused) / float(N)
    
    out_file = out_dir / sub_f
    with open(out_file, 'w') as fp:
        for pid, s in zip(pair_ids, final_ranks):
            fp.write(f"{pid} {s:.6f}\n")
    print(f"[+] Written {len(pair_ids)} scores -> {out_file}")

zip_path = out_dir / 'submission_v23_reclaimed_sota.zip'
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, sub_f, test_f in tracks:
        zf.write(out_dir / sub_f, arcname=sub_f)

print(f"\n[+] Created Reclaimed SOTA Package: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
print("=" * 80)
