import os, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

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

# Load base submissions
v10 = read_zip("nayeem_v10_disentangled/submission_v10_superblend.zip")
v13 = read_zip("nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip")

# Load V15 Biometrics
df_faces = pd.read_csv("nayeem_v15_age_polarisation/output/dev_faces_age_gender.csv")
df_voices = pd.read_csv("nayeem_v15_age_polarisation/output/dev_voices_age_gender.csv")

face_age_map = {row['rel_path'].replace('\\', '/'): float(row['age']) for _, row in df_faces.iterrows()}
face_gender_map = {row['rel_path'].replace('\\', '/'): int(row['gender']) for _, row in df_faces.iterrows()}
voice_age_map = {row['archive_path'].replace('\\', '/'): float(row['estimated_age']) for _, row in df_voices.iterrows()}

tasks = [
    ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
    ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
    ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
    ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt"),
]

pair_meta = {}
for track, lang, cond, mem, gt_file in tasks:
    txt_dev = [p for p in Path('.').rglob(Path(gt_file).name) if track in str(p) and 'dev_set' in str(p)][0]
    with open(txt_dev) as f:
        for line in f:
            if line.strip():
                parts = line.strip().split()
                v_rel = f"{track}/{parts[1]}"
                f_rel = f"{track}/{parts[2]}"
                pair_meta[f"{track}/{lang}:{parts[0]}"] = (v_rel, f_rel)

# Try different age penalty weights lambda in [0.0, 0.02, 0.05, 0.08, 0.12]
eval_script = Path("dev_estimated_ground_truth_v3/evaluate_proxy_v3.py")

for weight_base, name_base, base_dict in [(v13, "V13_Prototypes", v13), (v10, "V10_SuperBlend", v10)]:
    print(f"\n=================== Tuning V15 Age Penalty on {name_base} ===================")
    for lam in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15]:
        out_dir = Path(f"tmp_eval_polarised_{name_base}")
        for sub in ['no_gender', 'gender']:
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
            
        for track, lang, cond, mem, gt_file in tasks:
            out_file = out_dir / mem
            lines_to_write = []
            txt_dev = [p for p in Path('.').rglob(Path(gt_file).name) if track in str(p) and 'dev_set' in str(p)][0]
            with open(txt_dev) as f:
                pairs = [l.strip().split()[0] for l in f if l.strip()]
                
            for p in pairs:
                orig_s = base_dict[f"{mem}:{p}"]
                meta_key = f"{track}/{lang}:{p}"
                v_rel, f_rel = pair_meta[meta_key]
                f_age = face_age_map.get(f_rel, 37.0)
                v_age = voice_age_map.get(v_rel, 29.0)
                age_gap = abs(f_age - v_age)
                
                # Penalty if age gap > 12 years
                penalty = max(0.0, (age_gap - 12.0) / 25.0) * lam
                
                # Gender penalty for no_gender track
                if track == "no_gender":
                    f_gen = face_gender_map.get(f_rel, 1)
                    v_gen = 1 if v_age > 28.5 else 0
                    if f_gen != v_gen:
                        penalty += 0.5 * lam
                        
                adjusted_s = orig_s - penalty
                lines_to_write.append(f"{p} {adjusted_s:.6f}\n")
                
            with open(out_file, 'w') as fp:
                fp.writelines(lines_to_write)
                
        # Zip and evaluate
        tmp_zip = Path(f"tmp_polarised_{name_base}.zip")
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(out_dir):
                for f in files:
                    p = Path(root) / f
                    zf.write(p, p.relative_to(out_dir))
                    
        import subprocess
        res = subprocess.run([sys.executable, str(eval_script), str(tmp_zip)], capture_output=True, text=True)
        for line in res.stdout.strip().split('\n'):
            if 'Raw V3 Proxy' in line or 'Calibrated Predicted Dev' in line:
                print(f"  Lambda={lam:.2f} | {line.strip()}")
        tmp_zip.unlink(missing_ok=True)
