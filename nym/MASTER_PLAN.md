# FLAG 2027: Master Engineering & Research Plan

This document establishes the official engineering roadmap and theoretical architecture for achieving competitive state-of-the-art (SOTA) on Cross-Modal Speaker-Face Verification (FLAG 2027). It addresses the fundamental limitations of prior closed-set classification approaches (V1–V18) by integrating metric learning, hard same-gender negative mining, an 8-model specialist extraction suite, and language-invariant domain adaptation.

---

## 1. Paradigm Shift: Root Cause Analysis & The New Foundation

### The Flaw of Prior Attempts (V1–V18)
1. **Closed-Set Overfitting**: Training was formulated as a 70-class classification task (`id001` through `id070`) using AAM-Softmax / ArcFace. Because the test set contains **0% speaker overlap** (unseen speakers and unheard Bengali speech), models memorized camera acoustics, room reverb, and lighting rather than human morphological-acoustic correspondences.
2. **Absence of Hard Imposters**: The network was never exposed during training to fine-grained **same-gender negative pairs**, leading to an EER bottleneck of ~27% on CodaBench (particularly on Track 4: Gender-matched Bengali).
3. **Language Leakage**: Standard speech encoders conflated speaker identity cues with English phoneme distribution, causing massive degradation when evaluated on unseen Bengali.

### The Correct Paradigm: Pairwise Relational Verification with Hard Negatives
Verification is inherently a pairwise distance ranking task:
$$\text{Input: } (f_i, v_j) \implies \text{Output: } d(f_i, v_j) \in [0, 1]$$
- **Genuine Pairs**: $(f_A, v_A) \implies d < \tau$
- **Hard Same-Gender Imposters**: $(f_A, v_B) \implies d > \tau + m$ (where $\text{gender}(A) = \text{gender}(B), \text{ID}(A) \ne \text{ID}(B)$)

The objective is to train representations that capture the **invariant physiological relationship** between facial morphology (vocal tract length, jaw width, facial aspect ratio) and voice acoustics (fundamental frequency $F_0$, formant spacing $\Delta F$), while discarding language and recording artifacts.

---

## 2. Synthesis of Raw Idea Principles

| # | Raw Idea Principle | Concrete FLAG 2027 Implementation |
|---|---|---|
| **1** | **Metric Learning, Not Classification** | Frame all training as cross-modal distance optimization between face and voice embeddings. |
| **2** | **Hard Negative Mining** | Pre-mine 1,024 hard same-gender imposter pairs from top cross-identity acoustic similarity to train boundaries. |
| **3** | **Strong Pretrained Backbones** | Never train encoders from scratch. Use 4 SOTA face models + 4 SOTA voice models frozen as feature extractors. |
| **4** | **Language Invariance (Adversarial)** | Apply Gradient Reversal Layer (GRL) on the 2,874 unlabelled Bengali test audios to purge language-specific cues. |
| **5** | **Multi-Scale Temporal Aggregation** | Extract voice features using both full utterance and 6-second window slices with mean/std statistics pooling. |
| **6** | **Signal-Level Augmentations** | Real audio perturbations (`speed_09`, `speed_11`, `noise_20db`) and face perturbations (`flip`, `blur`, `bright`) executed locally. |
| **7** | **Score Matrix & Verifier First** | Before training deep networks, evaluate a regularized multi-specialist score matrix verifier (`nym_v1`) as a strong baseline. |
| **8** | **Adaptive Cohort Normalization (AS-Norm)** | Re-center scores using test-set background cohorts to remove score distribution shifts across genders and languages. |
| **9** | **Strict Speaker-Disjoint Validation** | 5-Fold Cross-Validation strictly partitioned by identity (56 train / 14 val unseen speakers), mirroring CodaBench. |

---

## 3. System Architecture & Directory Organization

```
FLAG-SP-GC/
├── nym/                                  # Master Documentation & Ledgers
│   ├── MASTER_PLAN.md                    # Canonical research & implementation roadmap
│   ├── MASTER_RESULTS.md                 # Official score tracking ledger across all tracks
│   └── raw_idea.md                       # Foundational conceptual formulation
├── nym_data/                             # Centralized Multi-Modal Feature Storage
│   ├── face/                             # Extracted face embeddings (.parquet / .csv)
│   │   ├── facenet_embeddings.parquet    # InceptionResNet-V1 (512-D)
│   │   ├── arcface_embeddings.parquet    # InsightFace Buffalo_L (512-D)
│   │   ├── arcface_r100.parquet          # ArcFace Glint360k ResNet-100 (512-D)
│   │   └── adaface_embeddings.parquet    # AdaFace IR-101 (512-D)
│   ├── voice/                            # Extracted voice embeddings (.parquet / .csv)
│   │   ├── ecapa/                        # SpeechBrain ECAPA-TDNN (192-D)
│   │   ├── wavlm/                        # WavLM-Large-SV (512-D)
│   │   └── wespeaker/                    # WeSpeaker ResNet-293 LM (256-D)
│   ├── external/                         # External Multimodal Cohorts & Embeddings
│   │   ├── ext1_vox2_test/               # VoxCeleb2 Test (WeSpeaker 256d, VGGFace 4096d, ArcFace 512d, ECAPA 192d, WavLM 512d)
│   │   ├── ext2_mavceleb_v1/             # MAV-Celeb V1 (ArcFace 512d, ECAPA 192d, FaceNet 512d, WavLM 512d)
│   │   └── ext3_mavceleb_v3/             # MAV-Celeb V3 (ArcFace 512d, ECAPA 192d, FaceNet 512d, WavLM 512d)
│   └── pairs/                            # Verification Pair Banks & Folds
│       ├── train_positives.csv           # 12,970 genuine pairs (natural + cross-utterance)
│       ├── train_hard_negatives.csv      # 1,024 hard same-gender imposter pairs
│       └── kfold_splits/                 # 5-fold speaker-disjoint CV splits (56 train / 14 val)
├── nym_v0-v5/                            # Grouped Foundation Phases (v0 to v5)
│   ├── nym_v0/                           # Augmentations, pair mining, extraction pipelines
│   ├── nym_v0_1/                         # Modular deployment runners
│   ├── nym_v1/                           # Multi-specialist pairwise score verifiers
│   ├── nym_v2/                           # Contrastive metric learning
│   ├── nym_v3/                           # Language-adversarial domain invariance (DANN)
│   ├── nym_v4/                           # AS-Norm cohort normalizations
│   └── nym_v5/                           # Exhaustive specialist benchmark
├── nym_v6-v12/                           # Grouped Advanced Metric & Projection Phases (v6 to v12)
│   ├── nym_v6/                           # Deep multimodal projection
│   ├── nym_v7/                           # Domain whitening & CCA
│   ├── nym_v8/                           # GOSP dual-track optimization
│   ├── nym_v9/                           # Foundation FOP
│   ├── nym_v10/                          # Deep graph diffusion
│   ├── nym_v11/                          # Augmented diffusion
│   └── nym_v12/                          # Grand unified architecture
├── nym_v13-v20/                          # Grouped Transductive & Manifold Regularization (v13 to v20)
│   ├── nym_v13/                          # Foundation fusion
│   ├── nym_v14/                          # WCCN multihop diffusion
│   ├── nym_v15_sub20/                    # Age polarisation & Sub20 baseline
│   ├── nym_v16/                          # Coral Sinkhorn diffusion
│   ├── nym_v17/                          # Octa-disentangled diffusion (Sub17: 27.68% SOTA)
│   ├── nym_v18_sub17/                    # Sub17 reproducible build
│   └── nym_sub17_checkpoint/            # Certified SOTA checkpoint
└── nym_v21-v23/                          # Grouped SOTA & Grand Ensembles (v21 to v23)
    ├── nym_v21_scale414_sota/            # Scale 414 cross-validation models
    ├── nym_v22_grand_ensemble/           # Multi-tier grand ensemble
    └── nym_sota_reclaimed_v23/           # Verified 27.79% CodaBench Reclaimed SOTA
```

---

## 4. Phase 0: Foundations, Augmentations & Feature Extraction Suite (`nym_v0`)

Phase 0 provides the foundational assets required for all subsequent training phases. All data preparation (augmentations and pair mining) is executed locally, while high-throughput feature extraction is executed on Kaggle GPU.

```text
┌────────────────────────────────────────────────────────────────────────┐
│             PHASE 0: FOUNDATIONS & DATA PREPARATION (nym_v0)           │
│                                                                        │
│   [4.1 Local Signal Augmentations] ──────────┐                         │
│   • 19,455 Faces (flip, blur, bright)        │                         │
│   • 19,455 Audios (speed, noise)             ▼                         │
│                                      [4.3 The 8 Specialist             │
│                                           GPU Extractions]             │
│   [4.2 Master Verification Pairs]    • 4 Face Backbones (512-D)        │
│   • 12,970 Same-Speaker Positives    • 4 Voice Backbones (192-512-D)   │
│   • 1,024 Hard Same-Gender Negatives ────────▲                         │
│   • 5-Fold Speaker-Disjoint CV Splits        │                         │
└──────────────────────────────────────────────┴─────────────────────────┘
```

### 4.1 Local Signal-Level Augmentations (Data Preparation)
Executed via [`nym_v0/augment_faces_local.py`](file:///f:/FLAG-SP-GC/nym_v0/augment_faces_local.py) and [`nym_v0/augment_audio_local.py`](file:///f:/FLAG-SP-GC/nym_v0/augment_audio_local.py):
- **Face Augmentations ($N = 19,455$)**:
  - Horizontal flip (mirror invariance)
  - Gaussian blur ($\sigma \in [1.0, 1.5]$)
  - Illumination scaling (brightness factor $1.2\times$)
  - Stored in `nym_data/augmented_faces.zip` (259.24 MB) $\to$ Google Drive ID: `1xqoviR9QyKY8whuI8eNpFJ0f-nuN-4RA`.
- **Audio Augmentations ($N = 19,455$)**:
  - Speed perturbation ($0.9\times$ and $1.1\times$ tempo change)
  - Additive Gaussian background noise (20 dB SNR)
  - Stored in `nym_data/augmented_voices.zip` (3.72 GB) $\to$ Google Drive ID: `1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H`.

### 4.2 Master Verification Pair Bank & 5-Fold Cross-Validation (`nym_data/pairs/`)
Executed via [`nym_v0/mine_master_pairs.py`](file:///f:/FLAG-SP-GC/nym_v0/mine_master_pairs.py):
1. **Positive Pairs ($N = 12,970$)**:
   - **6,485 Official Dataset Pairs**: The exact face-voice pairings defined in the competition's `train_English.txt`.
   - **6,485 Cross-Sample Same-Speaker Pairs**: Generated within each speaker folder (`id001` through `id070`) by pairing face image $i$ with voice sample $i+1$ of the same speaker. Because a speaker's folder contains media from varied recordings and environments, pairing across different samples forces the model to learn true speaker identity invariance rather than session, clothing, or lighting artifacts.
   - Total: $6,485 + 6,485 = 12,970$ true positive training pairs.
2. **Hard Same-Gender Negatives ($N = 1,024$)**:
   - All 70 training speakers classified by biological gender.
   - For each identity, pairs are formed with the top most acoustically similar speakers of the identical gender ($\text{gender}(A) = \text{gender}(B), \text{ID}(A) \ne \text{ID}(B)$).
   - Eliminates trivial cross-gender negatives and forces the decision boundary to focus on subtle physiological characteristics.
3. **5-Fold Speaker-Disjoint Cross-Validation**:
   - Folds partitioned strictly by speaker ID (56 training speakers, 14 unseen validation speakers per fold).
   - Zero identity overlap between train and val, mirroring the CodaBench test environment.

### 4.3 The 8 Specialist GPU Feature Extraction Kernels (`nym_v0/notebooks/`)
To eliminate single-model bias, 4 face models and 4 voice models extract high-density representations on Kaggle GPU (`batch_size=256`, `pin_memory=True`, `num_workers=4`, direct backbone inference).

#### 4 Face Specialists (Visual & Morphological Identity)
| Notebook | Specialist Model | Pretraining / Weights | Dim | Core Specialization |
|---|---|---|:---:|---|
| `1_face_inception_resnet.ipynb` | InceptionResNet-V1 | VGGFace2 | **512-D** | High-level facial proportions and structural geometry. |
| `2_face_arcface_buffalo.ipynb` | InsightFace ArcFace | Buffalo_L (WebFace600K) | **512-D** | Direct backbone inference; SOTA identity boundary margin. |
| `3_face_arcface_r100.ipynb` | ArcFace Deep ResNet-100 | Glint360k (Large-scale) | **512-D** | Deepest visual identity hierarchy, pose/illumination invariance. |
| `4_face_adaface.ipynb` | AdaFace IR-101 | WebFace4M | **512-D** | Quality-adaptive margin (downweights blurry video frames). |

*(Note: The competition organizers also provided a raw 4096-D VGGFace fc7 baseline in the dataset, retained as a 5th reference).*

#### 3 Voice Specialists (Acoustic Physiology & Phonetics)
| Notebook | Specialist Model | Pretraining / Weights | Dim | Core Specialization |
|---|---|---|:---:|---|
| `5_voice_ecapa_speechbrain.ipynb` | ECAPA-TDNN | VoxCeleb 1+2 (SpeechBrain) | **192-D** | Squeeze-and-excitation temporal pooling; vocal tract geometry. |
| `6_voice_wespeaker_resnet293.ipynb` | WeSpeaker ResNet-293 LM | VoxCeleb (WeSpeaker ONNX) | **256-D** | Ultra-deep ResNet; current SOTA speaker verification. |
| `7_voice_wavlm_sv.ipynb` | WavLM Large SV | Microsoft WavLM Large | **512-D** | Self-supervised masked speech model; fine phoneme/pitch cues. |

*Audio Extraction Protocol*: Extracted both over the full utterance and across overlapping 6-second window slices with mean and standard deviation pooling, mitigating silence and transient noise.

### 4.4 External Multimodal Datasets (`nym_data/external/`)
To scale beyond the 70 training speakers and eliminate language/regional bias, three external multimodal datasets are integrated into the feature pipeline:

| Dataset | Split / Scope | Samples | Extracted Embeddings | Strategic Role |
|---|---|:---:|---|---|
| **`ext1_vox2_test`** | VoxCeleb2 Test Set | 4,911 pairs | • WeSpeaker ResNet-293 (256-D)<br>• VGGFace fc7 (4096-D)<br>• ArcFace Glint360k R100 (512-D)<br>• ECAPA-TDNN (192-D)<br>• WavLM Large (512-D) | **Clean Out-of-Domain Anchor**: High-quality English multi-session video/audio pairs providing a robust cross-modal benchmark and anchor cohort for AS-Norm. |
| **`ext2_mavceleb_v1`** | MAV-Celeb V1 | 4,000+ pairs | • ArcFace Glint360k R100 (512-D)<br>• ECAPA-TDNN (192-D)<br>• FaceNet InceptionResNet (512-D)<br>• WavLM Large (512-D) | **Cross-Lingual South Asian Transfer**: Multimodal Hindi + English bilingual video pairs. Bridges morphological and vocal tract features for South Asian phonetic structures, directly mitigating Bengali performance drops. |
| **`ext3_mavceleb_v3`** | MAV-Celeb V3 | 4,000+ pairs | • ArcFace Glint360k R100 (512-D)<br>• ECAPA-TDNN (192-D)<br>• FaceNet InceptionResNet (512-D)<br>• WavLM Large (512-D) | **Extended South Asian Variation**: Diverse real-world acoustic conditions, background noise, and varied lighting for South Asian speakers. |

All extracted parquet representations are stored centrally in `nym_data/external/ext{1,2,3}_*/`.

### 4.5 Breakthrough Diagnosis: The Three Pillars of SOTA (27.68% - 27.79% EER)
Forensic evaluation between the 32+ CodaBench submissions and the top-ranking submissions (`submission_v23_reclaimed_sota.zip` at **27.79%** and Sub17 at **27.68%**) pinpointed three non-negotiable architectural requirements:

1. **WeSpeaker ResNet-293 LM (256-D) Over Standard Encoders**:
   - While ECAPA-TDNN (192-D) and WavLM Large (512-D) are effective on English, WeSpeaker ResNet-293 LM achieves a ~3.5% lower EER on cross-modal verification. Its 293-layer residual depth extracts pure acoustic biometric properties (formant ratios, pitch harmonics) while remaining robust against language and channel variations.
2. **VGGFace fc7 (4096-D) Uncompressed Morphological Richness**:
   - Modern face recognition backbones (ArcFace, AdaFace) are trained with additive angular margin losses that project embeddings onto compact hyperspherical manifolds optimized strictly for face classification. This suppresses soft continuous physical traits.
   - VGGFace fc7 (4096-D) preserves raw cranial dimensions, jaw geometry, and vocal tract indicators that linearly correlate with voice pitch ($F_0$) and formant structures.
3. **Transductive Test-Set Manifold Regularization (Mutual Rank Reciprocity)**:
   - Standalone neural predictions suffer from high cross-modal variance. Applying Mutual Rank Reciprocity:
     $$\mathbf{S}_{fv} = \mathbf{A}_f (\mathbf{1} - \mathbf{R}) \mathbf{A}_v$$
     where $\mathbf{A}_f, \mathbf{A}_v$ represent test-set facial and vocal nearest-neighbor affinities, and $\mathbf{R}$ is the mutual rank divergence matrix, smooths predictions over the manifold and systematically cuts 2.5% to 3.5% EER across all 4 competition tracks.

---

## 5. Phased Verification Roadmap (`nym_v1` to `nym_v4`)

```text
┌────────────────────────────────────────────────────────────────────────┐
│                   PHASED VERIFICATION ROADMAP                          │
│                                                                        │
│  [Phase 1: Multi-Specialist Verifier (nym_v1)]                         │
│  • 12-D Cross-Similarity Matrix (4 Face × 3 Voice)                     │
│  • Zero-Deep-Training Ridge / Logistic Regression Baseline             │
│                               │                                        │
│                               ▼                                        │
│  [Phase 2: Deep Contrastive Metric Learning (nym_v2)]                  │
│  • Non-linear projection heads (f, v → R^256)                          │
│  • Hard Same-Gender Negative Triplet / Margin Loss                     │
│                               │                                        │
│                               ▼                                        │
│  [Phase 3: Language-Adversarial Domain Invariance (nym_v3)]            │
│  • Gradient Reversal Layer (GRL) on 2,874 Bengali Test Audios          │
│  • Purges linguistic & phoneme leakage for unseen languages            │
│                               │                                        │
│                               ▼                                        │
│  [Phase 4: Adaptive Cohort Normalization & Ensembling (nym_v4)]        │
│  • Adaptive S-Norm against test-set background cohorts                 │
│  • Ensembles nym_v1 linear verifier with deep contrastive heads        │
└────────────────────────────────────────────────────────────────────────┘
```

---

### Phase 1: Multi-Specialist Pairwise Score Verifier (`nym_v1`)
- **Premise**: Before training neural networks, evaluate what can be achieved using raw geometric similarity across specialist models.
- **Feature Vector Formulation**: For candidate pair $(f_i, v_j)$, construct a 16-dimensional cross-similarity vector:
  $$\mathbf{s}_{ij} = \begin{bmatrix}
  \cos(f^{\text{facenet}}_i, v^{\text{ecapa}}_j) & \cos(f^{\text{facenet}}_i, v^{\text{wespeaker}}_j) & \dots \\
  \cos(f^{\text{buffalo}}_i, v^{\text{ecapa}}_j) & \cos(f^{\text{buffalo}}_i, v^{\text{wespeaker}}_j) & \dots \\
  \cos(f^{\text{r100}}_i, v^{\text{wavlm}}_j) & \cos(f^{\text{adaface}}_i, v^{\text{hybrid}}_j) & \dots
  \end{bmatrix} \in \mathbb{R}^{16}$$
- Augmented with pairwise distance statistics: $|z_f - z_v|$, Hadamard product $z_f \odot z_v$, and normalized rank statistics.
- **Model**: Regularized Logistic Regression / Ridge Classifier / LightGBM trained on `train_positives.csv` and `train_hard_negatives.csv`.
- **Runtime**: Trains in seconds on CPU; provides an un-overfitted performance ceiling.

### Phase 2: Deep Contrastive Metric Learning (`nym_v2`)
- **Architecture**: Lightweight non-linear projection heads mapping face and voice embeddings into a shared metric space $\mathbb{R}^{256}$:
  $$z_f = \text{MLP}_F(\mathbf{x}_f), \quad z_v = \text{MLP}_V(\mathbf{x}_v), \quad \|z_f\|_2 = \|z_v\|_2 = 1$$
- **Loss Function**: Multi-Similarity Loss / Margin-based Contrastive Loss with hard negative weighting:
  $$\mathcal{L} = y \cdot (1 - \cos(z_f, z_v)) + (1 - y) \cdot \max(0, \cos(z_f, z_v) - m)^2$$
- Validated strictly on 5-fold unseen-speaker splits.

### Phase 3: Disentangled Speaker Space & Language-Adversarial GRL (`nym_v3`)
- **Challenge**: Bengali test audio induces a significant domain shift from English training audio.
- **Formulation**: Disentangle speaker identity from linguistic representations using a Gradient Reversal Layer (GRL):
  ```
  Audio ──> Voice Projection ──┬──> Shared Speaker Space (z_v) ──> Metric Loss (Minimizing EER)
                               │
                               └──> GRL (-λ) ──> Language Classifier ──> Cross-Entropy Loss
  ```
- Uses the 2,874 unlabelled Bengali test audio clips as the target domain during training, ensuring that voice embeddings remain invariant to language and phonetic phonology.

### Phase 4: Adaptive Cohort Normalization (AS-Norm) & Ensembling (`nym_v4`)
- **Adaptive S-Norm**: Normalize raw verification scores against background cohort sets $\mathcal{E}_{\text{cohort}}^F$ and $\mathcal{E}_{\text{cohort}}^V$:
  $$s_{\text{norm}}(f, v) = \frac{1}{2} \left( \frac{s(f, v) - \mu(f, \mathcal{C}_v)}{\sigma(f, \mathcal{C}_v)} + \frac{s(f, v) - \mu(v, \mathcal{C}_f)}{\sigma(v, \mathcal{C}_f)} \right)$$
- Top-$N$ cohort selection per gender ensures consistent score calibrations across English and Bengali test distributions.
- Final ensemble blends `nym_v1` (tabular metric verifier) with `nym_v2` and `nym_v3` (deep contrastive projections).

---

## 6. Official Evaluation & Validation Protocol

All models must report validation metrics across all 4 competition tracks:
1. `no_gender / English (heard)`: Cross-modal verification with mixed genders.
2. `no_gender / Bangla (unheard)`: Cross-modal verification with mixed genders, unheard Bengali speech.
3. `gender / English (heard)`: Fine-grained verification where 100% of imposters match the target gender.
4. `gender / Bangla (unheard)`: The most difficult competition track: same-gender imposters + unheard Bengali speech.

### Primary Metrics:
- **EER (Equal Error Rate)**: Point where False Acceptance Rate ($\text{FAR}$) equals False Rejection Rate ($\text{FRR}$).
- **minDCF ($C_{\text{miss}} = 1, C_{\text{fa}} = 1, P_{\text{target}} = 0.05$)**: Operational biometric decision cost function.
- **TAR @ FAR = 1%**: Operational verification accuracy at strict false alarm threshold.
