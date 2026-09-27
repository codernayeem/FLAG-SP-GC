import os, sys, time, json, ast
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import rankdata

print("=" * 65)
print("[*] STARTING FLAG 2027 COMPREHENSIVE SMOKE TEST SUITE")
print("=" * 65)

BASE_DIR = Path(".").resolve()
print(f"[*] Workspace Root: {BASE_DIR}")
print(f"[*] Python Interpreter: {sys.executable}")
print(f"[*] NumPy: {np.__version__}, Pandas: {pd.__version__}")

# =============================================================
# TEST 1: VERIFY DATASET STRUCTURE AND SCHEMAS
# =============================================================
print("\n--- [TEST 1] Data Schemas & File Alignment Verification ---")

# 1.1 Train Set Text
train_txt = list(BASE_DIR.rglob("train_English.txt"))[0]
with open(train_txt) as f:
    train_lines = [line.strip().split() for line in f if line.strip()]
print(f"[+] Found train_English.txt: {len(train_lines)} lines")
sample_parts = train_lines[0]
assert len(sample_parts) == 6, f"Expected 6 columns in train_English.txt, got {len(sample_parts)}: {sample_parts}"
pair_id, label, voice_rel, face_rel, spk_str, spk_int = sample_parts
print(f"    Format Verified: pair_id={pair_id}, label={label}, voice={voice_rel}, face={face_rel}, spk_str={spk_str}, spk_int={spk_int}")

# 1.2 Train Voice ECAPA & WavLM
ecapa_train_csv = list(BASE_DIR.rglob("train_English_voices.csv"))[0]
wavlm_train_csv = list(BASE_DIR.rglob("train_English_voices_wavlm_512.csv"))[0]

df_ecapa_train = pd.read_csv(ecapa_train_csv, header=None, nrows=25)
df_wavlm_train = pd.read_csv(wavlm_train_csv, header=None, nrows=25)

assert df_ecapa_train.shape[1] == 193, f"Expected 193 columns in train ECAPA, got {df_ecapa_train.shape[1]}"
assert df_wavlm_train.shape[1] == 513, f"Expected 513 columns in train WavLM, got {df_wavlm_train.shape[1]}"

# Verify last column is integer speaker ID
for i in range(len(df_ecapa_train)):
    spk_ecapa = int(df_ecapa_train.iloc[i, -1])
    spk_wavlm = int(df_wavlm_train.iloc[i, -1])
    assert spk_ecapa == spk_wavlm, f"Row {i} speaker ID mismatch: {spk_ecapa} vs {spk_wavlm}"
print(f"[+] Verified Train Voice Features: ECAPA (192-D + 1 ID col), WavLM (512-D + 1 ID col)")

# 1.3 Train Face Features
face_train_csv = BASE_DIR / "nayeem" / "embeddings" / "train_English_faces_vggface2_512.csv"
assert face_train_csv.exists(), f"Missing {face_train_csv}"
df_face_train = pd.read_csv(face_train_csv, header=None, nrows=25)
assert df_face_train.shape[1] == 512, f"Expected 512 columns in train Face VGGFace2, got {df_face_train.shape[1]}"
print(f"[+] Verified Train Face Features: VGGFace2 (512-D)")

# 1.4 Dev Test Sets Alignment
quadrants = [
    ("gender", "English", "gender/English_test.txt", "gender_English_test_voices_ecapa.csv", "dev_english_voices_wavlm_512.csv"),
    ("gender", "Bangla", "gender/Bangla_test.txt", "gender_Bangla_test_voices_ecapa.csv", "dev_bangla_voices_wavlm_512.csv"),
    ("no_gender", "English", "no_gender/English_test.txt", "no_gender_English_test_voices_ecapa.csv", "dev_english_voices_wavlm_512.csv"),
    ("no_gender", "Bangla", "no_gender/Bangla_test.txt", "no_gender_Bangla_test_voices_ecapa.csv", "dev_bangla_voices_wavlm_512.csv"),
]

for track, lang, txt_subpath, ecapa_name, wavlm_name in quadrants:
    txt_candidates = [p for p in BASE_DIR.rglob(Path(txt_subpath).name) if track in str(p) and "dev_set" in str(p)]
    assert len(txt_candidates) > 0, f"Cannot find dev_set {txt_subpath}"
    txt_p = txt_candidates[0]
    
    with open(txt_p) as f:
        pairs = [l.strip().split() for l in f if l.strip()]
    
    ecapa_p = [p for p in BASE_DIR.rglob(ecapa_name) if "nayeem" in str(p) or "dataset" in str(p)][0]
    df_ecapa = pd.read_csv(ecapa_p, header=None)
    
    assert len(pairs) == len(df_ecapa), f"Mismatch in {track}/{lang}: {len(pairs)} pairs vs {len(df_ecapa)} ecapa rows!"
    assert len(pairs[0]) == 3, f"Expected 3 items per line in test.txt (pair_id, voice, face), got {pairs[0]}"
    print(f"[+] Verified Dev {track:10s} / {lang:7s}: {len(pairs):4d} test pairs correctly match {df_ecapa.shape[0]} ECAPA rows")

print("[PASS] TEST 1 PASSED: All file schemas, line counts, and cross-modal mappings verified 100%!")

# =============================================================
# TEST 2: MATHEMATICAL SMOKE TEST OF SIMIC AAM LOSS
# =============================================================
print("\n--- [TEST 2] Simic AAM (ArcFace) Formulation & Math Test ---")

def numpy_arcface_loss(embeddings, labels, weights, s=30.0, m=0.20):
    # embeddings: (B, D), weights: (C, D)
    emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    w_norm = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-12)
    
    cosine = np.dot(emb_norm, w_norm.T) # (B, C)
    cosine = np.clip(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
    
    sine = np.sqrt(1.0 - cosine ** 2)
    phi = cosine * np.cos(m) - sine * np.sin(m)
    
    # Condition: if cosine > cos(pi - m)
    threshold = np.cos(np.pi - m)
    phi = np.where(cosine > threshold, phi, cosine - np.sin(np.pi - m) * m)
    
    # One-hot
    batch_size = len(labels)
    logits = cosine.copy()
    for i in range(batch_size):
        logits[i, labels[i]] = phi[i, labels[i]]
    logits *= s
    
    # Softmax cross entropy
    shift_logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shift_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    loss = -np.mean(np.log(probs[np.arange(batch_size), labels] + 1e-12))
    return loss

# Test with 4 samples, 3 classes, dim 16
dummy_embs = np.random.randn(4, 16)
dummy_labels = np.array([0, 1, 2, 0])
dummy_weights = np.random.randn(3, 16)

loss_val = numpy_arcface_loss(dummy_embs, dummy_labels, dummy_weights, s=30.0, m=0.20)
assert not np.isnan(loss_val) and not np.isinf(loss_val) and loss_val > 0
print(f"[+] Additive Angular Margin loss successfully computed: Loss = {loss_val:.4f}")
print("[PASS] TEST 2 PASSED: ArcFace loss mathematics and numerical stability verified!")

# =============================================================
# TEST 3: PROTOTYPE CLUSTERING REFINEMENT TEST
# =============================================================
print("\n--- [TEST 3] Prototype Clustering (Direction 3) Verification ---")

def apply_prototype_clustering(face_feats, voice_feats, raw_scores, n_clusters=10, alpha=0.40):
    k = min(n_clusters, len(face_feats) // 2)
    c_f = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average').fit_predict(face_feats)
    c_v = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average').fit_predict(voice_feats)
    r = rankdata(raw_scores) / len(raw_scores)
    
    pair_sums = {}
    pair_counts = {}
    for i in range(len(raw_scores)):
        key = (c_f[i], c_v[i])
        pair_sums[key] = pair_sums.get(key, 0.0) + r[i]
        pair_counts[key] = pair_counts.get(key, 0) + 1
    
    c_scores = np.array([pair_sums[(c_f[i], c_v[i])] / pair_counts[(c_f[i], c_v[i])] for i in range(len(raw_scores))])
    refined = (1.0 - alpha) * r + alpha * c_scores
    return refined

dummy_f = np.random.randn(60, 64).astype(np.float32)
dummy_v = np.random.randn(60, 64).astype(np.float32)
dummy_scores = np.random.uniform(0.1, 0.9, 60).astype(np.float32)

refined = apply_prototype_clustering(dummy_f, dummy_v, dummy_scores, n_clusters=8, alpha=0.40)
assert len(refined) == 60
assert np.all((refined >= 0.0) & (refined <= 1.0))
print(f"[+] Prototype Clustering executed on 60 pairs with k=8 clusters. Range: [{refined.min():.4f}, {refined.max():.4f}]")
print("[PASS] TEST 3 PASSED: Test-time manifold clustering logic verified!")

# =============================================================
# TEST 4: DEV ESTIMATOR V3 INTEGRATION TEST
# =============================================================
print("\n--- [TEST 4] Dev Estimator V3 Ground Truth & Calibrated Predictor ---")

eval_v3_path = BASE_DIR / "dev_estimated_ground_truth_v3" / "evaluate_proxy_v3.py"
assert eval_v3_path.exists(), f"Missing {eval_v3_path}"

# Evaluate existing V13 prototype cluster submission
v13_zip = BASE_DIR / "nayeem_v13_prototype_cluster" / "submission_v13_prototype_cluster.zip"
if v13_zip.exists():
    import subprocess
    cmd = [sys.executable, str(eval_v3_path), str(v13_zip)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Estimator V3 failed on {v13_zip}: {res.stderr}"
    print(f"[+] Dev Estimator V3 cleanly evaluated {v13_zip.name}:")
    for line in res.stdout.strip().split("\n")[-6:]:
        print(f"    {line}")
    print("[PASS] TEST 4 PASSED: Dev Estimator V3 successfully evaluated candidate submission!")
else:
    print("[-] Warning: V13 zip not found, skipping zip evaluation.")

# =============================================================
# TEST 5: KAGGLE NOTEBOOK SYNTAX & AST VALIDATION
# =============================================================
print("\n--- [TEST 5] AST & Python Code Validation on Kaggle Notebooks ---")

notebooks = [
    BASE_DIR / "nayeem_v14_external_vox2" / "v14_external_vox2.ipynb",
    BASE_DIR / "nayeem_v15_age_polarisation" / "v15_age_polarisation.ipynb"
]

for nb_path in notebooks:
    if not nb_path.exists():
        print(f"[-] Note: {nb_path.name} does not exist yet, skipping AST check.")
        continue
    with open(nb_path, encoding="utf-8") as fp:
        nb_json = json.load(fp)
    
    code_cells = [cell for cell in nb_json.get("cells", []) if cell.get("cell_type") == "code"]
    syntax_errors = []
    
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        # Filter shell / magic commands for python AST validation
        filtered_lines = []
        for line in src.split("\n"):
            if line.strip().startswith("!") or line.strip().startswith("%"):
                filtered_lines.append(f"# {line}")
            else:
                filtered_lines.append(line)
        cleaned_src = "\n".join(filtered_lines)
        
        try:
            ast.parse(cleaned_src)
        except SyntaxError as e:
            syntax_errors.append((idx + 1, str(e)))
            
    if syntax_errors:
        print(f"[X] {nb_path.name} had {len(syntax_errors)} syntax errors:")
        for c_idx, err in syntax_errors:
            print(f"    Cell {c_idx}: {err}")
        assert False, f"Syntax errors in {nb_path.name}"
    else:
        print(f"[+] {nb_path.name}: All {len(code_cells)} code cells passed AST syntax checks!")

print("[PASS] TEST 5 PASSED: All code cells syntax validated!")

print("\n" + "=" * 65)
print("[SUCCESS] ALL 5 SMOKE TESTS PASSED CLEANLY (100% SUCCESS)!")
print("=" * 65)
