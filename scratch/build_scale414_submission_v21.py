import numpy as np
import pandas as pd
from pathlib import Path
import zipfile
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import time

def l2_norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

print("=" * 80)
print(" GENERATING SOTA SUBMISSION V21: 428 IDENTITIES (19,792 PAIRS) HYBRID RIDGE+MLP")
print("=" * 80)

# 1. Load All Challenge Training Features
print("[*] Loading Challenge Training Features (70 identities)...")
fn_chal_all = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/facenet/train_real_facenet_512d.parquet').values
arc_chal_all = pd.read_parquet('nym_data/kaggle_staging_embeddings/face/arcface_r100/train_real_r100_512d.parquet').values
ec_chal_all = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/ecapa/train_real_ecapa_full.parquet').values
wav_chal_all = pd.read_parquet('nym_data/kaggle_staging_embeddings/voice/wavlm/train_real_wavlm_full.parquet').values

face_chal_fused = np.hstack([l2_norm(arc_chal_all), l2_norm(fn_chal_all)])
voice_chal_fused = np.hstack([l2_norm(wav_chal_all), l2_norm(ec_chal_all)])

# Load Challenge Positive Pairs across all folds
splits_dir = Path('nym_data/kaggle_staging_embeddings/splits')
all_train_dfs = [pd.read_parquet(splits_dir / f'fold_{k}_train.parquet') for k in range(5)]
# Combine all folds and drop duplicates
df_chal_pairs = pd.concat(all_train_dfs, ignore_index=True).drop_duplicates(subset=['pair_id'])
pos_chal = df_chal_pairs[df_chal_pairs['label'] == 1]

f_chal_train = face_chal_fused[pos_chal['row_idx'].values]
v_chal_train = voice_chal_fused[pos_chal['voice_row_idx'].values]
print(f"Challenge unique positive training pairs: {len(f_chal_train)} across {pos_chal['spk_id'].nunique()} IDs")

# 2. Load All External Features (358 identities, 6,822 pairs)
print("[*] Loading External Features (358 identities)...")
p1 = Path('nym_ext1_vox2_test/output/vox2_test_features')
p2 = Path('nym_ext2_mavceleb_v1/output/ext2_features')
p3 = Path('nym_ext3_mavceleb_v3/output/ext3_features')

fn_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_facenet_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_facenet_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_facenet_512d.parquet').values])
arc_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_arcface_r100_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_arcface_r100_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_arcface_r100_512d.parquet').values])
ec_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_ecapa_192d.parquet').values, pd.read_parquet(p2/'ext_mavv1_ecapa_192d.parquet').values, pd.read_parquet(p3/'ext_mavv3_ecapa_192d.parquet').values])
wav_ext = np.vstack([pd.read_parquet(p1/'ext_vox2test_wavlm_512d.parquet').values, pd.read_parquet(p2/'ext_mavv1_wavlm_512d.parquet').values, pd.read_parquet(p3/'ext_mavv3_wavlm_512d.parquet').values])

face_ext_fused = np.hstack([l2_norm(arc_ext), l2_norm(fn_ext)])
voice_ext_fused = np.hstack([l2_norm(wav_ext), l2_norm(ec_ext)])

m1 = pd.read_parquet(p1 / 'ext_vox2test_metadata.parquet')['identity']
m2 = pd.read_parquet(p2 / 'ext_mavv1_metadata.parquet')['identity']
m3 = pd.read_parquet(p3 / 'ext_mavv3_metadata.parquet')['identity']
ext_ids = pd.concat([m1, m2, m3], ignore_index=True)
print(f"External positive training pairs: {len(face_ext_fused)} across {ext_ids.nunique()} IDs")

# 3. Stack into Grand Unified 428-Identity Training Corpus
F_train_all = np.vstack([f_chal_train, face_ext_fused])
V_train_all = np.vstack([v_chal_train, voice_ext_fused])
total_identities = pos_chal['spk_id'].nunique() + ext_ids.nunique()
print(f"\n[+] GRAND UNIFIED TRAINING POOL: {len(F_train_all)} pairs across {total_identities} unique identities!")

# 4. Feature Centering
f_mean = np.mean(F_train_all, axis=0, keepdims=True)
v_mean = np.mean(V_train_all, axis=0, keepdims=True)

F_train_c = F_train_all - f_mean
V_train_c = V_train_all - v_mean

# 5. Train Symmetric Ridge Specialist Models
print("[*] Training Symmetric Multi-Scale Ridge Projectors (alpha=50.0)...")
t0 = time.time()
v2f_ridge = Ridge(alpha=50.0).fit(V_train_c, F_train_c)
f2v_ridge = Ridge(alpha=50.0).fit(F_train_c, V_train_c)
print(f"    Ridge models fitted in {time.time() - t0:.1f}s")

# 6. Train Symmetric Non-Linear MLP Specialist Models
print("[*] Training Symmetric Non-Linear MLP Projectors (512-dim hidden, 30 iterations)...")
t0 = time.time()
mlp_v2f = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
mlp_v2f.fit(V_train_c, F_train_c)

mlp_f2v = MLPRegressor(hidden_layer_sizes=(512,), activation='relu', max_iter=30, alpha=0.01, random_state=42)
mlp_f2v.fit(F_train_c, V_train_c)
print(f"    MLP models fitted in {time.time() - t0:.1f}s")

# 7. Generate Predictions for all 4 tracks
out_dir = Path("nym_v21_scale414_sota")
(out_dir / "gender").mkdir(parents=True, exist_ok=True)
(out_dir / "no_gender").mkdir(parents=True, exist_ok=True)

tracks = [
    ('gender', 'English', 'gender_English', 'gender/sub_score_v4_English_heard.txt'),
    ('gender', 'Bangla', 'gender_Bangla', 'gender/sub_score_v4_Bangla_unheard.txt'),
    ('no_gender', 'English', 'no_gender_English', 'no_gender/sub_score_v4_English_heard.txt'),
    ('no_gender', 'Bangla', 'no_gender_Bangla', 'no_gender/sub_score_v4_Bangla_unheard.txt'),
]

print("\n[*] Predicting on 4 official evaluation tracks...")
for cat, lang, tr, sub_file in tracks:
    with open(f'dataset/dev_set/{cat}/{lang}_test.txt') as fp:
        lines = [l.strip().split() for l in fp if l.strip()]
    pair_ids = [l[0] for l in lines]
    
    # Load dev features
    arc_dev = pd.read_parquet(f'nym_data/kaggle_staging_embeddings/face/arcface_r100/dev_{tr}_r100_512d.parquet').values
    fn_dev = pd.read_parquet(f'nym_data/kaggle_staging_embeddings/face/facenet/dev_{tr}_facenet_512d.parquet').values
    wav_dev = pd.read_parquet(f'nym_data/kaggle_staging_embeddings/voice/wavlm/dev_{tr}_wavlm_full.parquet').values
    ec_dev = pd.read_parquet(f'nym_data/kaggle_staging_embeddings/voice/ecapa/dev_{tr}_ecapa_full.parquet').values
    
    f_dev = np.hstack([l2_norm(arc_dev), l2_norm(fn_dev)]) - f_mean
    v_dev = np.hstack([l2_norm(wav_dev), l2_norm(ec_dev)]) - v_mean
    
    # Ridge scores
    s_r_v2f = np.sum(l2_norm(v2f_ridge.predict(v_dev)) * l2_norm(f_dev), axis=1)
    s_r_f2v = np.sum(l2_norm(f2v_ridge.predict(f_dev)) * l2_norm(v_dev), axis=1)
    s_ridge = 0.5 * (s_r_v2f + s_r_f2v)
    
    # MLP scores
    s_m_v2f = np.sum(l2_norm(mlp_v2f.predict(v_dev)) * l2_norm(f_dev), axis=1)
    s_m_f2v = np.sum(l2_norm(mlp_f2v.predict(f_dev)) * l2_norm(v_dev), axis=1)
    s_mlp = 0.5 * (s_m_v2f + s_m_f2v)
    
    # Hybrid score (higher = stronger match)
    s_hybrid = 0.65 * s_ridge + 0.35 * s_mlp
    
    # Convert to distance: distance = -s_hybrid (or 1.0 - s_hybrid)
    # Competition metric expects lower distance for positive matches
    dist = 1.0 - s_hybrid
    
    out_file = out_dir / sub_file
    with open(out_file, 'w') as fp:
        for pid, d in zip(pair_ids, dist):
            fp.write(f"{pid} {d:.6f}\n")
    print(f"    Written {len(pair_ids)} scores -> {out_file}")

# 8. Create Submission Zip
zip_path = out_dir / "submission_v21_scale414_sota.zip"
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for cat, lang, tr, sub_file in tracks:
        zf.write(out_dir / sub_file, arcname=sub_file)

print(f"\n[+] Successfully created official submission package: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
print("=" * 80)
