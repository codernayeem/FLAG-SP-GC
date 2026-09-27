# `nym_v0`: Foundation Pre-Step (Data Augmentation & Pair Mining)

This module serves as the foundational pre-step (`v0`) for all subsequent experiments (`nym_v1`, `nym_v2`, ...). It transforms the raw static dataset into a rich, augmented, pairwise verification training bank.

---

## 1. What This Pre-Step Does

1. **Local Audio Augmentation (`augment_audio_local.py`)**:
   - Applies **Speed Perturbation** ($0.9\times$ and $1.1\times$) to simulate speaking tempo variations.
   - Injects **Additive Background Noise** ($\text{SNR} = 20\text{ dB}$) to simulate acoustic room variation.
   - Expands the 6,485 training voice clips into **19,455 diverse audio samples**.
2. **Local Face Augmentation (`augment_faces_local.py`)**:
   - Applies **Horizontal Flip (TTA)** to remove lighting and pose asymmetry.
   - Applies **Mild Gaussian Blur** ($\sigma = 1.2$) to simulate compressed video frames.
   - Applies **Illumination Jitter** ($\pm 20\%$) to simulate dynamic ambient lighting.
   - Expands the 6,485 training face crops into **19,455 diverse visual samples**.
3. **Master Verification Pair Mining (`mine_master_pairs.py`)**:
   - **True Positives**: Direct frame-audio pairs + cross-utterance positives (Face from recording 1 $\leftrightarrow$ Voice from recording 2 of the same speaker).
   - **Hard Same-Gender Negatives**: Computes full cross-identity cosine similarity across the 70 training speakers, mining the top-5 **highest-similarity imposter voices within the same gender**.
   - **5-Fold Speaker-Disjoint CV**: Splits the 70 speakers into 5 folds (56 train / 14 val) ensuring zero identity leakage, exactly mirroring the CodaBench test environment.

---

## 2. File Organization

```
nym_v0/
├── README.md                      # This documentation
├── augment_audio_local.py         # Core: Local audio augmentation engine
├── augment_faces_local.py         # Core: Local face augmentation engine
├── mine_master_pairs.py           # Core: Verification pair miner & 5-fold CV split generator
├── run_v0_pipeline.py             # Core: Single orchestrator for local pre-step
├── notebooks/                     # Canonical suite: 8 High-Throughput Specialist Notebooks + Smoke Test
│   ├── 0_gpu_smoke_test.ipynb
│   ├── 1_face_inception_resnet.ipynb
│   ├── 2_face_arcface_buffalo.ipynb
│   ├── 3_face_arcface_r100.ipynb
│   ├── 4_face_adaface.ipynb
│   ├── 5_voice_ecapa_speechbrain.ipynb
│   ├── 6_voice_wespeaker_resnet293.ipynb
│   ├── 7_voice_wavlm_sv.ipynb
│   └── 8_voice_wavlm_ecapa_hybrid.ipynb
└── scripts/                       # Internal utilities & generators
    ├── generate_all_modular_notebooks.py
    └── monitor_kaggle_extractions.py
```


Outputs are saved directly into [`nym_data/`](file:///f:/FLAG-SP-GC/nym_data):
- `nym_data/augmented/voices/` (19,455 audio files)
- `nym_data/augmented/faces/` (19,455 face images)
- `nym_data/augmented_faces.zip` (259.24 MB - ready for Google Drive upload)
- `nym_data/augmented_voices.zip` (3.72 GB - ready for Google Drive upload)
- `nym_data/pairs/train_positives.csv` (12,970 positive pairs)
- `nym_data/pairs/train_hard_negatives.csv` (1,024 hard imposter negative pairs)
- `nym_data/pairs/kfold_splits/` (5-Fold speaker-disjoint CV splits)

---

## 3. High-Throughput Modular Extraction Suite (`nym_v0/notebooks/`)

Every model is isolated into a standalone notebook with **high-throughput GPU saturation** (`batch_size=256` for Vision, batched PyTorch/ONNX for Voice, `num_workers=4`, `pin_memory=True`):

| # | Notebook | Specialist Model | Modality | Output Dimension & Mode |
| :---: | :--- | :--- | :--- | :--- |
| **0** | [`0_gpu_smoke_test.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/0_gpu_smoke_test.ipynb) | GPU VRAM Benchmark | Sanity Check | Validates 10+ GB VRAM allocation & environment. |
| **1** | [`1_face_inception_resnet.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/1_face_inception_resnet.ipynb) | InceptionResNet-V1 | Face | 512-D (VGGFace2 pretrained) |
| **2** | [`2_face_arcface_buffalo.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/2_face_arcface_buffalo.ipynb) | InsightFace ArcFace | Face | 512-D (ResNet-50 w600k backbone) |
| **3** | [`3_face_arcface_r100.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/3_face_arcface_r100.ipynb) | ArcFace Glint360k | Face | 512-D (Deep ResNet-100, 17M faces / 360K IDs) |
| **4** | [`4_face_adaface.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/4_face_adaface.ipynb) | AdaFace IR-101 | Face | 512-D (Quality-adaptive margin) |
| **5** | [`5_voice_ecapa_speechbrain.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/5_voice_ecapa_speechbrain.ipynb) | SpeechBrain ECAPA | Voice | 192-D (Full + 6s Slices Mean/Std pooling) |
| **6** | [`6_voice_wespeaker_resnet293.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/6_voice_wespeaker_resnet293.ipynb) | WeSpeaker ResNet-293 LM | Voice | 256-D (Full + 6s Slices Mean/Std pooling) |
| **7** | [`7_voice_wavlm_sv.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/7_voice_wavlm_sv.ipynb) | Microsoft WavLM-SV | Voice | 512-D (Full + 6s Slices Mean/Std pooling) |
| **8** | [`8_voice_wavlm_ecapa_hybrid.ipynb`](file:///f:/FLAG-SP-GC/nym_v0/notebooks/8_voice_wavlm_ecapa_hybrid.ipynb) | WavLM $\to$ ECAPA Hybrid | Voice | 192-D (Acoustic-phonetic pooling) |



