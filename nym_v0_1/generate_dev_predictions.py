"""
nym_v0_1: Official Dev Set Submission Generator
Generates cross-modal verification predictions on the 4 official Dev benchmark sets
using the trained multi-head rank-level ensemble (FaceNet + ArcFace-R100 + ECAPA + WavLM),
packaged strictly to competition submission standards.
"""

import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "nym_v0_1"

def fit_full_ridge_head(V_train, F_train, reg=100.0):
    D_v = V_train.shape[1]
    A = V_train.T @ V_train + reg * np.eye(D_v, dtype=np.float32)
    B = V_train.T @ F_train
    return np.linalg.solve(A, B)

def main():
    print("=" * 80)
    print(" [nym_v0_1] GENERATING OFFICIAL DEV SET PREDICTIONS")
    print("=" * 80)
    
    # 1. Load full training embeddings for fitting final production projection heads
    print("[*] Loading training embeddings for model fitting...")
    F_fn_train = pd.read_parquet(REPO_ROOT / 'nym_data/face/facenet/train_real_facenet_512d.parquet').values.astype(np.float32)
    F_r100_train = pd.read_parquet(REPO_ROOT / 'nym_data/face/arcface_r100/train_real_r100_512d.parquet').values.astype(np.float32)
    V_ecapa_train = pd.read_parquet(REPO_ROOT / 'nym_data/voice/ecapa/train_real_ecapa_full.parquet').values.astype(np.float32)
    V_wavlm_train = pd.read_parquet(REPO_ROOT / 'nym_data/voice/wavlm/train_real_wavlm_full.parquet').values.astype(np.float32)
    
    # Normalize
    F_fn_train /= np.maximum(np.linalg.norm(F_fn_train, axis=1, keepdims=True), 1e-12)
    F_r100_train /= np.maximum(np.linalg.norm(F_r100_train, axis=1, keepdims=True), 1e-12)
    V_ecapa_train /= np.maximum(np.linalg.norm(V_ecapa_train, axis=1, keepdims=True), 1e-12)
    V_wavlm_train /= np.maximum(np.linalg.norm(V_wavlm_train, axis=1, keepdims=True), 1e-12)
    
    # Fit Heads:
    # Head 1: ECAPA -> FaceNet
    print("[*] Fitting Head 1: ECAPA-TDNN -> Inception-ResNet FaceNet...")
    W1 = fit_full_ridge_head(V_ecapa_train, F_fn_train, reg=100.0)
    
    # Head 2: ECAPA -> ArcFace-R100
    print("[*] Fitting Head 2: ECAPA-TDNN -> ArcFace ResNet-100...")
    W2 = fit_full_ridge_head(V_ecapa_train, F_r100_train, reg=100.0)
    
    # Head 3: WavLM -> FaceNet
    print("[*] Fitting Head 3: WavLM-SV -> Inception-ResNet FaceNet...")
    W3 = fit_full_ridge_head(V_wavlm_train, F_fn_train, reg=100.0)
    
    dev_tracks = [
        ('no_gender', 'English', 'dev_no_gender_English'),
        ('no_gender', 'Bangla', 'dev_no_gender_Bangla'),
        ('gender', 'English', 'dev_gender_English'),
        ('gender', 'Bangla', 'dev_gender_Bangla')
    ]
    
    sub_zip_path = OUT_DIR / "submission_v0_1.zip"
    sub_txt_dir = OUT_DIR / "submission_files"
    sub_txt_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[*] Predicting on official dev sets...")
    with zipfile.ZipFile(sub_zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for cat, lang, track_key in dev_tracks:
            # Load dev embeddings
            f_fn_df = pd.read_parquet(REPO_ROOT / f'nym_data/face/facenet/{track_key}_facenet_512d.parquet')
            f_r100_df = pd.read_parquet(REPO_ROOT / f'nym_data/face/arcface_r100/{track_key}_r100_512d.parquet')
            v_ecapa_df = pd.read_parquet(REPO_ROOT / f'nym_data/voice/ecapa/{track_key}_ecapa_full.parquet')
            v_wavlm_df = pd.read_parquet(REPO_ROOT / f'nym_data/voice/wavlm/{track_key}_wavlm_full.parquet')
            
            pair_ids = f_fn_df.index.tolist()
            
            F_fn = f_fn_df.values.astype(np.float32)
            F_r100 = f_r100_df.values.astype(np.float32)
            V_ec = v_ecapa_df.values.astype(np.float32)
            V_wv = v_wavlm_df.values.astype(np.float32)
            
            # Normalize
            F_fn /= np.maximum(np.linalg.norm(F_fn, axis=1, keepdims=True), 1e-12)
            F_r100 /= np.maximum(np.linalg.norm(F_r100, axis=1, keepdims=True), 1e-12)
            V_ec /= np.maximum(np.linalg.norm(V_ec, axis=1, keepdims=True), 1e-12)
            V_wv /= np.maximum(np.linalg.norm(V_wv, axis=1, keepdims=True), 1e-12)
            
            # Project & compute cosine similarity
            P1 = V_ec @ W1
            P1 /= np.maximum(np.linalg.norm(P1, axis=1, keepdims=True), 1e-12)
            s1 = np.sum(F_fn * P1, axis=1)
            
            P2 = V_ec @ W2
            P2 /= np.maximum(np.linalg.norm(P2, axis=1, keepdims=True), 1e-12)
            s2 = np.sum(F_r100 * P2, axis=1)
            
            P3 = V_wv @ W3
            P3 /= np.maximum(np.linalg.norm(P3, axis=1, keepdims=True), 1e-12)
            s3 = np.sum(F_fn * P3, axis=1)
            
            # Rank-level fusion (65% Head 1, 20% Head 2, 15% Head 3)
            r1 = rankdata(s1) / len(s1)
            r2 = rankdata(s2) / len(s2)
            r3 = rankdata(s3) / len(s3)
            fused_score = 0.65 * r1 + 0.20 * r2 + 0.15 * r3
            
            # Format output lines
            out_lines = [f"{pid} {score:.6f}\n" for pid, score in zip(pair_ids, fused_score)]
            
            # Determine zip internal name matching submission conventions
            # convention: {category}/sub_score_v4_{lang}_{heard|unheard}.txt
            cond = 'heard' if lang == 'English' else 'unheard'
            sub_filename = f"sub_score_v4_{lang}_{cond}.txt"
            internal_arcname = f"{cat}/{sub_filename}"
            
            # Save local txt
            local_txt_path = sub_txt_dir / f"{cat}_{sub_filename}"
            with open(local_txt_path, 'w') as fp:
                fp.writelines(out_lines)
                
            # Add to zip
            zf.write(local_txt_path, arcname=internal_arcname)
            print(f"  [+] {track_key:25s}: {len(out_lines)} pairs -> {internal_arcname}")
            
    print(f"\n[OK] Submission package generated successfully at: {sub_zip_path}")
    print(f"     File size: {sub_zip_path.stat().st_size / 1024:.2f} KB")

if __name__ == "__main__":
    main()
