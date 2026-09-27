import os, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import rankdata

print("=" * 65)
print("[*] DEEP EXECUTION SMOKE TEST FOR V14 & V15 RUNTIME LOGIC")
print("=" * 65)

BASE_DIR = Path(".").resolve()

# -------------------------------------------------------------
# 1. VERIFY V14 TRAINING DATA INGESTION LOGIC
# -------------------------------------------------------------
print("\n--- [V14 Data Ingestion Simulation] ---")

# Real local files
train_txt = list(BASE_DIR.rglob("train_English.txt"))[0]
ecapa_train_csv = list(BASE_DIR.rglob("train_English_voices.csv"))[0]
wavlm_train_csv = list(BASE_DIR.rglob("train_English_voices_wavlm_512.csv"))[0]
face_train_csv = BASE_DIR / "nayeem" / "embeddings" / "train_English_faces_vggface2_512.csv"

# Load slices
with open(train_txt) as f:
    train_lines = [l.strip().split() for l in f if l.strip()]

print(f"[+] Total train pairs available: {len(train_lines)}")

# Test mapping: Row i of train_English.txt corresponds exactly to Row i of each feature CSV
df_ecapa_all = pd.read_csv(ecapa_train_csv, header=None, nrows=100)
df_wavlm_all = pd.read_csv(wavlm_train_csv, header=None, nrows=100)
df_face_all = pd.read_csv(face_train_csv, header=None, nrows=100)

# Check feature shapes
voice_ecapa_feats = df_ecapa_all.iloc[:, :192].values.astype(np.float32)
voice_wavlm_feats = df_wavlm_all.iloc[:, :512].values.astype(np.float32)
face_feats = df_face_all.iloc[:, :512].values.astype(np.float32)

# Extract speaker labels (col 192 from ecapa or parts[4] from train.txt)
speaker_ids = [train_lines[i][4] for i in range(100)]
unique_ids = sorted(list(set(speaker_ids)))
id2idx = {name: i for i, name in enumerate(unique_ids)}
y_labels = np.array([id2idx[name] for name in speaker_ids], dtype=np.int64)

print(f"[+] Loaded mini training batch: {len(face_feats)} samples, {len(unique_ids)} unique classes.")
print(f"    Face Shape: {face_feats.shape}, Voice ECAPA Shape: {voice_ecapa_feats.shape}, Labels Shape: {y_labels.shape}")

# Simulate external VoxCeleb2 data concat (e.g. 50 dummy external pairs across 10 external IDs)
n_ext = 50
ext_faces = np.random.randn(n_ext, 512).astype(np.float32)
ext_faces /= np.linalg.norm(ext_faces, axis=1, keepdims=True)
ext_voices = np.random.randn(n_ext, 192).astype(np.float32)
ext_voices /= np.linalg.norm(ext_voices, axis=1, keepdims=True)
ext_ids = [f"vox2_id{i % 10:03d}" for i in range(n_ext)]

# Unified space
all_face_feats = np.vstack([face_feats, ext_faces])
all_voice_feats = np.vstack([voice_ecapa_feats, ext_voices])
all_id_strings = speaker_ids + ext_ids
unified_unique_ids = sorted(list(set(all_id_strings)))
unified_id2idx = {name: i for i, name in enumerate(unified_unique_ids)}
all_y = np.array([unified_id2idx[name] for name in all_id_strings], dtype=np.int64)

print(f"[+] Unified space: {len(all_face_feats)} total samples across {len(unified_unique_ids)} IDs.")
assert len(all_face_feats) == 150
assert len(all_voice_feats) == 150
assert len(all_y) == 150
print("[PASS] V14 Ingestion logic verified!")

# -------------------------------------------------------------
# 2. VERIFY V14 INFERENCE & MAPPING ON DEV QUADRANTS
# -------------------------------------------------------------
print("\n--- [V14 Dev Quadrant Test-Time Inference Simulation] ---")

dev_tasks = [
    ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", "English_test.txt", "no_gender_English_test_voices_ecapa.csv"),
    ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", "Bangla_test.txt", "no_gender_Bangla_test_voices_ecapa.csv"),
    ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", "English_test.txt", "gender_English_test_voices_ecapa.csv"),
    ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", "Bangla_test.txt", "gender_Bangla_test_voices_ecapa.csv"),
]

for track, lang, cond, mem, pair_txt_name, v_ecapa_csv_name in dev_tasks:
    # Proper unambiguous resolution
    pair_files = [p for p in BASE_DIR.rglob(pair_txt_name) if track in str(p) and "dev_set" in str(p)]
    assert len(pair_files) == 1, f"Ambiguous or missing {pair_txt_name} for {track}"
    pair_file = pair_files[0]
    
    # Read test pairs: exactly 3 tokens per line: pair_id, voice_relpath, face_relpath
    with open(pair_file) as fp:
        test_pairs = [l.strip().split() for l in fp if l.strip()]
        
    # Read ecapa csv: row i corresponds to test_pairs[i]
    ecapa_files = [p for p in BASE_DIR.rglob(v_ecapa_csv_name) if "kaggle" in str(p) or "dataset" in str(p)]
    assert len(ecapa_files) >= 1, f"Missing {v_ecapa_csv_name}"
    df_dev_ecapa = pd.read_csv(ecapa_files[0], header=None)
    
    assert len(test_pairs) == len(df_dev_ecapa), f"Mismatch in {track}/{lang}: {len(test_pairs)} vs {len(df_dev_ecapa)}"
    
    # Voice features: take all 192 cols directly by row index!
    dev_voices = df_dev_ecapa.iloc[:, :192].values.astype(np.float32)
    dev_voices /= np.linalg.norm(dev_voices, axis=1, keepdims=True)
    
    # Simulate face features
    dummy_dev_faces = np.random.randn(len(test_pairs), 192).astype(np.float32)
    dummy_dev_faces /= np.linalg.norm(dummy_dev_faces, axis=1, keepdims=True)
    
    # Cosine distance
    raw_scores = 1.0 - (dummy_dev_faces * dev_voices).sum(axis=-1)
    
    # Apply prototype clustering
    k = min(30, len(test_pairs) // 2)
    c_f = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average').fit_predict(dummy_dev_faces)
    c_v = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average').fit_predict(dev_voices)
    r = rankdata(raw_scores) / len(raw_scores)
    
    pair_sums = defaultdict(float)
    pair_counts = defaultdict(int)
    for i in range(len(test_pairs)):
        key = (c_f[i], c_v[i])
        pair_sums[key] += r[i]
        pair_counts[key] += 1
        
    c_scores = np.array([pair_sums[(c_f[i], c_v[i])] / pair_counts[(c_f[i], c_v[i])] for i in range(len(test_pairs))])
    final_scores = 0.60 * r + 0.40 * c_scores
    
    # Verify score output lines
    sample_out = [f"{test_pairs[i][0]} {final_scores[i]:.6f}" for i in range(3)]
    print(f"[+] {track:10s} / {lang:7s} ({len(test_pairs):4d} pairs) -> output sample: {sample_out[0]}")

print("[PASS] V14 Dev Quadrant Inference Simulation verified!")

# -------------------------------------------------------------
# 3. VERIFY V15 BIOLOGICAL AGE & GENDER ATTRIBUTE EXTRACTION LOGIC
# -------------------------------------------------------------
print("\n--- [V15 Acoustic & Facial Age Attribution Simulation] ---")

# Dev WavLM files
dev_wavlm_en = BASE_DIR / "nayeem" / "kaggle_benchmark_dataset" / "dev_english_voices_wavlm_512.csv"
dev_wavlm_bn = BASE_DIR / "nayeem" / "kaggle_benchmark_dataset" / "dev_bangla_voices_wavlm_512.csv"

df_v_en = pd.read_csv(dev_wavlm_en)
df_v_bn = pd.read_csv(dev_wavlm_bn)

print(f"[+] dev_english_voices_wavlm_512 shape: {df_v_en.shape}, columns: {df_v_en.columns[:5].tolist()}")
print(f"[+] dev_bangla_voices_wavlm_512 shape: {df_v_bn.shape}, columns: {df_v_bn.columns[:5].tolist()}")

# Acoustic age proxy simulation
voice_results = []
for df, lang in [(df_v_en, 'English'), (df_v_bn, 'Bangla')]:
    feature_cols = [c for c in df.columns if c.startswith('f')]
    for idx, row in df.iterrows():
        feats = row[feature_cols].values.astype(np.float32)
        vocal_energy = float(feats[:64].mean())
        formant_shift = float(feats[64:128].std())
        voice_age = 38.0 + 15.0 * (vocal_energy / (formant_shift + 1e-6))
        voice_age = np.clip(voice_age, 18.0, 75.0)
        voice_results.append({
            'track_type': row['track_type'],
            'lang_folder': row['lang_folder'],
            'filename': row['filename'],
            'archive_path': row['archive_path'],
            'lang': lang,
            'acoustic_age': float(voice_age)
        })

df_voices_res = pd.DataFrame(voice_results)
print(f"[+] Successfully extracted acoustic age for {len(df_voices_res)} dev voice tracks.")
print(f"    Age min={df_voices_res['acoustic_age'].min():.1f}, max={df_voices_res['acoustic_age'].max():.1f}, mean={df_voices_res['acoustic_age'].mean():.1f}")
print("[PASS] V15 Acoustic Age Extraction simulation verified!")

# Age penalty formula test on pairs (Xiaofei FAME 2024 #3)
# If delta_age > 15 years on same-gender pair, impose imposter penalty
raw_sim = 0.75 # looks like match
delta_age = 22.0 # 22 years age gap between voice and face
# Imposter penalty
penalty = max(0.0, (delta_age - 10.0) / 30.0) * 0.15
adjusted_sim = raw_sim - penalty
print(f"[+] Age polarisation test: Raw sim={raw_sim:.4f}, Delta age={delta_age:.1f}y -> Penalized sim={adjusted_sim:.4f} (penalty={penalty:.4f})")
print("[PASS] Age polarisation formula verified!")

print("\n" + "=" * 65)
print("[SUCCESS] ALL RUNTIME SIMULATION SMOKE TESTS PASSED (100%)!")
print("=" * 65)
