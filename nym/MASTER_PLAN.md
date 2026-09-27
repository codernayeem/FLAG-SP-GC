# FLAG 2027: Master Engineering & Research Plan (From Scratch)

This document establishes the official engineering roadmap for achieving competitive SOTA on Cross-Modal Speaker-Face Verification (FLAG 2027), addressing the fundamental limitations of prior closed-set classification approaches.

---

## 1. Paradigm Shift: Why the Old Approach Failed & What We Must Do

### The Fundamental Flaw of V1–V18
- **Old Setup**: Treated training as 70-class speaker identification (`id001` through `id070`) using AAM-Softmax / ArcFace classification.
- **The Problem**: 
  1. The test set has **0% speaker overlap** with training (unseen speakers, unheard Bengali speech).
  2. With only 70 classes, networks memorize individual microphone acoustics, lighting, or vocal quirks rather than learning invariant human physiological face-to-voice correspondence.
  3. The network was never exposed to explicit **same-gender imposter pairs** during training.

### The Correct Paradigm: Pairwise Relational Verification with Hard Negatives
- Training must mirror the exact test evaluation:
  - Input: $(f_i, v_j)$
  - Output: Cross-modal distance $d(f_i, v_j) \in [0, 1]$
  - Objective:
    - Genuine pairs $(f_A, v_A) \to d < \tau$
    - **Hard Same-Gender Imposter pairs** $(f_A, v_B) \to d > \tau + \text{margin}$
- The model never learns "who" a speaker is; it learns the **physiological correlation** between facial morphology (jawline, vocal tract length, facial aspect ratio) and speech acoustics (fundamental frequency $F_0$, formant dispersion).

---

## 2. Directory Architecture & Naming Conventions

```
FLAG-SP-GC/
├── nym/                                  # Master documentation, trajectory records, validation ledger
│   ├── MASTER_PLAN.md                    # This master roadmap
│   ├── MASTER_RESULTS.md                 # Official score tracking ledger
│   └── PROTOCOLS.md                      # Evaluation, calibration & cross-validation protocols
├── nym_data/                             # Centralized multi-modal asset repository
│   ├── embeddings/                       # All feature representations
│   │   ├── face/                         # VGGFace (4096-D), InceptionResNet (512-D), ArcFace (512-D)
│   │   └── voice/                        # ECAPA (192-D), WavLM (512-D), WeSpeaker (256-D)
│   ├── pairs/                            # Mined verification pair banks
│   │   ├── train_positives.csv           # 6,485 natural positive pairs + cross-utterance pairs
│   │   ├── train_hard_negatives.csv      # Mined same-gender boundary imposter pairs
│   │   └── kfold_splits/                 # 5-fold speaker-disjoint cross-validation splits
│   └── augmented/                        # Augmented audio and face feature sets
├── nym_v1/                               # First generation experiment (Score Matrix Scorer)
├── nym_v2/                               # Second generation experiment (Pairwise Metric Learning)
└── archive_v13_v20/                      # Historical archive of legacy experiments V13-V20
```

---

## 3. Step-by-Step Implementation Roadmap

```mermaid
graph TD
    A["Phase 1: Multi-Specialist Embeddings (nym_data)"] --> B["Phase 2: Master Verification Pair Mining"]
    B --> C["Phase 3: Data Augmentation Engine (Audio & Visual)"]
    C --> D["Phase 4: nym_v1 (Zero-Deep-Training Multi-Score Scorer)"]
    D --> E["Phase 5: nym_v2 (Deep Pairwise Contrastive Metric Learning)"]
    E --> F["Phase 6: nym_v3 (Hard-Negative Mining + DANN Language Invariance)"]
    F --> G["Phase 7: nym_v4 (Adaptive Cohort Normalization AS-Norm)"]
```

---

### Phase 1: Multi-Specialist Embedding Repository (`nym_data/embeddings/`)
- Consolidate all face representations:
  - VGGFace fc7 (4096-D - Organizer baseline)
  - InceptionResNet-V1 (512-D - VGGFace2 pretrained)
  - ArcFace Buffalo_L (512-D - WebFace600K pretrained, via Colab/GPU)
- Consolidate all voice representations:
  - ECAPA-TDNN (192-D - SpeechBrain VoxCeleb)
  - WavLM Large / Base+ SV (512-D / 768-D - Self-supervised phonetic/speaker)
  - WeSpeaker ResNet-293 LM (256-D - SOTA speaker verification, via Colab/GPU)

### Phase 2: Master Verification Pair Mining (`nym_data/pairs/`)
- **Positive Pairs Bank**:
  - Direct video frame-audio matches from `train_English.txt` ($N = 6,485$).
  - Cross-utterance positive pairs: For speaker $S_k$, pair Face from utterance 1 with Voice from utterance 2.
- **Hard Same-Gender Negative Mining**:
  - Run gender classification on all 70 training speakers.
  - Compute full cross-identity similarity matrix.
  - For every face $f_{A}$, mine the top-5 most similar voices $v_{B}$ where $\text{gender}(A) = \text{gender}(B)$ and $\text{ID}(A) \ne \text{ID}(B)$.
  - Prevents random trivial negatives; forces model to learn subtle boundary discrimination.
- **5-Fold Speaker-Disjoint Cross-Validation**:
  - Split the 70 training speakers into 5 folds (56 train / 14 val per fold).
  - Validation speakers are completely unseen, exactly mirroring the CodaBench test environment.

### Phase 3: Data Augmentation Engine (`nym_data/augmented/`)
- **Audio Augmentation**:
  - Pitch shifting ($\pm 2$ semitones)
  - Speed perturbation ($0.9\times, 1.0\times, 1.1\times$)
  - SpecAugment (Time and frequency masking)
  - Additive background noise (SNR 10–20 dB)
- **Face Augmentation**:
  - Horizontal flip TTA
  - Mild color jitter & illumination scaling
  - Gaussian blur & compression jitter

### Phase 4: `nym_v1` — Pairwise Multi-Score Matrix & Linear Verifier (Zero Deep Training)
- **Objective**: Establish the ultimate non-training baseline using raw pre-extracted specialist features.
- For each candidate pair $(f, v)$, construct the 6D to 9D cross-similarity vector:
  $$\mathbf{s} = [\cos(F_{\text{vgg}}, V_{\text{ecapa}}), \, \cos(F_{\text{vgg}}, V_{\text{wavlm}}), \, \cos(F_{\text{inc}}, V_{\text{ecapa}}), \, \cos(F_{\text{inc}}, V_{\text{wavlm}}), \dots]$$
- Fit a regularized Logistic Regression / Ridge Verifier on the mined training pairs.
- Evaluates in seconds on CPU with zero risk of overfitting.

### Phase 5: `nym_v2` — Deep Pairwise Contrastive Metric Learning
- **Architecture**: Lightweight projection heads ($f \to z_f \in \mathbb{R}^{256}$, $v \to z_v \in \mathbb{R}^{256}$).
- **Loss Function**: Margin-based Contrastive Loss / InfoNCE on explicitly mined Hard Negatives:
  $$\mathcal{L} = y \cdot \|z_f - z_v\|^2 + (1 - y) \cdot \max(0, m - \|z_f - z_v\|)^2$$
- Validated on 5-fold unseen-speaker cross-validation.

### Phase 6: `nym_v3` — Hard-Negative Contrastive + DANN Language Invariance
- Combines the pairwise verification head with a Gradient Reversal Layer (GRL) on the 2,874 unlabelled Bengali test clips to ensure the voice projection remains invariant across English and Bengali phonology.

### Phase 7: `nym_v4` — Adaptive Cohort Normalization (AS-Norm) & Test Manifold Integration
- Apply statistical score re-centering against background cohorts $\mathcal{C}_f, \mathcal{C}_v$.
- Integrate multi-scale test-set consensus clustering and mutual rank reciprocity to break below 20% on all tracks.
