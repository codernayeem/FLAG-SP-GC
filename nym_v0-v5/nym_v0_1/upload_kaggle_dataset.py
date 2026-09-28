"""
nym_v0_1: Kaggle Dataset Creator for Foundation Embeddings
Packages all extracted face and voice foundation embeddings, pairs, and CV splits
into a clean Kaggle dataset (nayeem898/flag-2027-foundation-embeddings).
"""

import os
import shutil
import subprocess
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGING_DIR = REPO_ROOT / "nym_data/kaggle_staging_embeddings"

def stage_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)

def main():
    print("=" * 80)
    print(" [nym_v0_1] PREPARING KAGGLE EMBEDDINGS DATASET STAGING DIRECTORY")
    print("=" * 80)
    
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Stage Face Models
    face_models = ['facenet', 'adaface', 'arcface_buffalo', 'arcface_r100']
    for m in face_models:
        src_dir = REPO_ROOT / "nym_data/face" / m
        if src_dir.exists():
            for p in src_dir.glob("*.parquet"):
                dst = STAGING_DIR / "face" / m / p.name
                stage_file(p, dst)
    print("[+] Staged all Face foundation model embeddings.")
    
    # 2. Stage Voice Models (WavLM & ECAPA; WeSpeaker will be added in v2 update)
    voice_models = ['wavlm', 'ecapa']
    for m in voice_models:
        src_dir = REPO_ROOT / "nym_data/voice" / m
        if src_dir.exists():
            for p in src_dir.glob("*.parquet"):
                dst = STAGING_DIR / "voice" / m / p.name
                stage_file(p, dst)
    print("[+] Staged all Voice foundation model embeddings (WavLM, ECAPA).")
    
    # 3. Stage 5-Fold Dev-Mirroring CV Splits
    splits_dir = REPO_ROOT / "nym_v0_1/splits"
    if splits_dir.exists():
        for p in splits_dir.glob("*.parquet"):
            dst = STAGING_DIR / "splits" / p.name
            stage_file(p, dst)
    print("[+] Staged 5-Fold speaker-disjoint CV splits.")
    
    # 4. Stage Pairs & Manifests
    pairs_dir = REPO_ROOT / "nym_data/pairs"
    for f in ["train_positives.csv", "train_hard_negatives.csv"]:
        src_file = pairs_dir / f
        if src_file.exists():
            stage_file(src_file, STAGING_DIR / "pairs" / f)
    print("[+] Staged mined positive and hard-negative imposter pairs.")
    
    # 5. Write dataset-metadata.json
    metadata = {
        "title": "FLAG 2027 Foundation Embeddings",
        "id": "nayeem898/flag-2027-foundation-embeddings",
        "licenses": [
            {
                "name": "CC0-1.0"
            }
        ]
    }
    with open(STAGING_DIR / "dataset-metadata.json", "w") as fp:
        json.dump(metadata, fp, indent=2)
    print("[+] Generated dataset-metadata.json.")
    
    # 6. Write README.md
    readme_content = """# FLAG 2027 Pre-extracted Foundation Model Embeddings

This dataset provides pre-extracted embeddings for the FLAG 2027 Cross-Modal Face-Voice Verification Challenge.

## Contents
- **`face/`**:
  - `facenet/`: 512-D Inception-ResNet-v1 (VGGFace2)
  - `adaface/`: 512-D IR-50 Adaptive Margin (WebFace4M)
  - `arcface_buffalo/`: 512-D ResNet-50 Buffalo_L (InsightFace)
  - `arcface_r100/`: 512-D Deep ResNet-100 (Glint360k)
- **`voice/`**:
  - `wavlm/`: 512-D Microsoft WavLM Large SV (full, seg_mean, seg_std)
  - `ecapa/`: 192-D SpeechBrain ECAPA-TDNN (full, seg_mean, seg_std)
- **`splits/`**:
  - `fold_{0..4}_train.parquet`
  - `fold_{0..4}_val_no_gender.parquet`
  - `fold_{0..4}_val_gender.parquet`
- **`pairs/`**:
  - `train_positives.csv`
  - `train_hard_negatives.csv`

## Usage in Kaggle Notebooks
```python
import pandas as pd

# Load face and voice parquets
F = pd.read_parquet('/kaggle/input/flag-2027-foundation-embeddings/face/facenet/train_real_facenet_512d.parquet')
V = pd.read_parquet('/kaggle/input/flag-2027-foundation-embeddings/voice/ecapa/train_real_ecapa_full.parquet')
```
"""
    with open(STAGING_DIR / "README.md", "w") as fp:
        fp.write(readme_content)
    print("[+] Generated dataset README.md.")
    
    # 7. Upload dataset using Kaggle CLI
    print("\n[*] Uploading dataset to Kaggle...")
    cmd = [
        "kaggle", "datasets", "create",
        "-p", str(STAGING_DIR),
        "-r", "zip"
    ]
    print(f"[*] Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Stderr:", result.stderr)
        
    print("\n[OK] Staging and creation process completed.")

if __name__ == "__main__":
    main()
