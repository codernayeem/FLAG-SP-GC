import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

def read_zip(p):
    d = {}
    with zipfile.ZipFile(p) as zf:
        for n in zf.namelist():
            for line in zf.read(n).decode('utf-8').splitlines():
                if line.strip():
                    parts = line.split()
                    d[f'{n}:{parts[0]}'] = float(parts[-1])
    return d

v20_path = 'archive/v13_v20/nayeem_v20_mutual_reciprocity/submission_v20_mutual_reciprocity.zip'
skt_path = 'skt_v3/submission/submission_v3_team_fusion.zip'
v16_path = 'archive/v13_v20/nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip'
v21_path = 'nym_v21_scale414_sota/submission_v21_scale414_sota.zip'

v20 = read_zip(v20_path)
skt = read_zip(skt_path)
v16 = read_zip(v16_path)
v21 = read_zip(v21_path)

tracks = [
    'gender/sub_score_v4_English_heard.txt',
    'gender/sub_score_v4_Bangla_unheard.txt',
    'no_gender/sub_score_v4_English_heard.txt',
    'no_gender/sub_score_v4_Bangla_unheard.txt'
]

print("=" * 80)
print(" CORRELATION MATRIX WITH OFFICIAL CODABENCH SOTA (27.68% - 27.79%)")
print("=" * 80)

for tr in tracks:
    keys = [k for k in v20 if k.startswith(tr)]
    r_v20 = [v20[k] for k in keys]
    r_skt = [skt[k] for k in keys]
    r_v16 = [v16[k] for k in keys]
    r_v21 = [v21[k] for k in keys]
    
    rho_skt, _ = spearmanr(r_v20, r_skt)
    rho_v16, _ = spearmanr(r_v20, r_v16)
    rho_v21, _ = spearmanr(r_v20, r_v21)
    
    print(f"\nTrack: {tr}")
    print(f"   SKT-V3F (27.68%) vs V20 (27.79%): Spearman rho = {rho_skt:.4f}")
    print(f"   V16-OT  (28.80%) vs V20 (27.79%): Spearman rho = {rho_v16:.4f}")
    print(f"   V21-Ext (Scale)  vs V20 (27.79%): Spearman rho = {rho_v21:.4f}")
