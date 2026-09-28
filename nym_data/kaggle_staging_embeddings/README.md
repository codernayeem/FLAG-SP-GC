# FLAG 2027 Pre-extracted Foundation Model Embeddings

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
