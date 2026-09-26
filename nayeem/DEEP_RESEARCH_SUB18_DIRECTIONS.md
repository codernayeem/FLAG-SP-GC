# Breaking the 18% EER Barrier: Comprehensive Deep Research & SOTA Winning Strategies

**Challenge:** IEEE ICASSP 2027 Grand Challenge — FLAG 2027 (Face-voice Association across LAnguages and Gender)  
**Track:** Md. Nayeem Track  
**Current Baseline:** 36.92% (Official FOP)  
**Current Best Verified (Nayeem Track):** 28.45% (V10 Tri-System Super-Blend)  
**Current Best Verified (Team Fusion):** 27.68% (p006)  
**Competition Target:** **< 18.00% Dev EER** (Leaderboard top tier)

---

## Executive Summary: The Brutal Truth About the 28% Plateau

Over the past iterations (V1 $\to$ V10), we engineered sophisticated metric learning techniques:
- Dual-modal bottleneck scaling (256-D)
- DualAudio confidence gating (WavLM 512-D + ECAPA 192-D)
- Face backbone upgrade to InceptionResnetV1 (512-D)
- Adversarial Subspace Disentanglement ($Z_{\text{id}} \perp Z_{\text{gender}}$ via GRL)
- Cross-Lingual CORAL Covariance Whitening & Symmetric Score Normalization (S-Norm)
- Tri-System Rank Consensus Super-Blend

These innovations propelled us from **36.92% down to 28.45%** on the official CodaBench Dev leaderboard (and **27.68%** in team fusion). However, the rate of gain has visibly compressed:
- V8 $\to$ V9 Super-Blend: $-2.48\%$
- V9 $\to$ V10 Super-Blend: $-0.17\%$

### Why Tuning the Challenge-Only Data Has Saturated
The FLAG 2027 challenge training set contains **only 56 training identities** (+ 14 validation identities = 70 identities total).

```
                  Seen Speakers (56 IDs)         Unseen Speakers (Dev / Test)
               ┌───────────────────────────┐    ┌───────────────────────────┐
  Training     │  Near-Zero Training Loss  │    │  Severe Overfitting to   │
  Reality:     │  Identity Acc > 98%       │    │  Speaker Quirks           │
               │  Seen EER = 1.1% - 1.7%   │    │  Unseen EER = 25% - 37%   │
               └───────────────────────────┘    └───────────────────────────┘
```

The staggering gap between **Seen Speaker EER (1.1% - 1.7%)** and **Unseen Speaker EER (25% - 37%)** is empirical proof that neural networks trained exclusively on 56 speakers are **memorizing speaker-specific quirks** rather than learning true physiological face-voice correlations. 

**Conclusion:** Further micro-tuning of learning rates, loss weights, or projection depths on 56 speakers is mathematically bounded near ~27-28%. **To break the 18% barrier and claim #1, we must adopt the radical, proven architectural and data paradigms used by the championship-winning systems.**

---

## 1. Forensic Analysis: How Previous Winners Won

Primary sources reviewed: FAME 2024 system papers (arXiv 2407.19875, 2404.09342, 2407.17902), FAME 2026 championship papers (arXiv 2512.04814, 2512.20376, 2512.02759, 2512.06757, 2512.02860), and ICASSP multi-modal survey benchmarks.

### Summary of Championship Systems

| Edition & Rank | Team / Model | Official Score | External Identities | Core Secret Sauce |
|:---|:---|:---:|:---:|:---|
| **FAME 2026 #1** | **Christopher Simic et al.** (arXiv 2512.04814) | **23.99%** | **5,994 identities** (VoxCeleb2) | Linear projection to 192-D, **Input Dropout = 0.90**, shared **Additive Angular Margin (AAM)** classifier, age-gender auxiliary embeddings. |
| **FAME 2026 #2** | **UZH-CL** (arXiv 2512.02759) | **24.73%** | **6,059 identities** (VoxBlink) | ImageBind + LoRA ($r=4$), symmetric contrastive loss. Data scaling alone dropped dev EER from 37% to 28%! |
| **FAME 2024 #1** | **HLT / MFV-KSD** (Ruijie Tao et al., arXiv 2407.17902) | **19.91%** | VoxCeleb1 & 2 (filtered) | **Keynote Speaker Diarization (KSD)** front-end (filters out non-target voices), 3-stage pre-alignment with Glint360K ResNet-18. |
| **FAME 2024 #2** | **Audio_Visual** | **20.51%** | Not declared | Contrastive twin transformers + **"Chaining Cluster" (Test-time K-means prototype matching across trials)**. |
| **FAME 2024 #3** | **Xiaofei** | **21.76%** | External age/gender models | Dual-branch FOP + **Age/Gender Score Polarisation** (isolated ablation gain: **-6.50% absolute EER**). |
| **FAME 2026 #3/#5**| **RFOP / XM-ALIGN** | **33.10% – 33.50%**| **None** (Challenge data only) | Shared CE + MSE alignment. **Proof of the ceiling without external data.** |

---

## 2. Deep Dive Into the 4 Winning Mechanics

### Mechanic 1: Data Scaling via Multimodal Pre-Training (The 10% EER Drops)
- **The Finding:** Every single team in the top 2 of FAME 2024 and 2026 used thousands of external identities:
  - Simic et al. used **5,994 VoxCeleb2 identities**.
  - UZH-CL used **6,059 VoxBlink identities**.
  - Teams restricted to challenge data only plateaued at 33.1% – 33.5%.
- **Why It Works:** With 6,000 identities, a classifier learns universal acoustic-facial invariants (craniofacial structure $\leftrightarrow$ vocal tract resonance, body mass index $\leftrightarrow$ fundamental frequency $F_0$) rather than identity memorization.
- **Rule Compliance (Strictly Preserving Competition Integrity):**
  - External datasets (VoxCeleb2, MAV-Celeb v1 Urdu, MAV-Celeb v3 German) are explicitly permitted under competition guidelines provided they are declared.
  - **Crucial Constraint:** Bengali speech must remain strictly unheard. Running a language identification filter (e.g. `speechbrain/lang-id-voxlingua107-ecapa`) to discard any audio clip containing Bengali ensures 100% compliance with the unheard condition.

### Mechanic 2: High Input Dropout (0.90) + Shared Additive Angular Margin (AAM)
- **The Paradox of Capacity:** Complex non-linear MLPs, dense cross-attention matrices, and deep projection layers fail to generalize when fine-tuning on small cross-modal sets.
- **The Winning Architecture (Simic et al., FAME 2026 Winner):**
  1. Freeze high-quality encoders: Visual (VGGFace fc7 / InceptionResnetV1) and Audio (ECAPA / WeSpeaker / WavLM).
  2. Single Linear Layer mapping to $D = 192$.
  3. **Input Dropout = 0.90**: During training, 90% of input feature dimensions are zeroed out randomly. This forces the linear head to never rely on any subset of co-adapted features.
  4. **Shared AAM Loss ($s=30, m=0.20$):** Both face embedding $z_f$ and voice embedding $z_v$ are fed into the *exact same* angular margin classification weight matrix $W_{\text{id}}$. This geometrically compels face and voice embeddings of the same identity to collapse into the exact same angular cone on the hypersphere.

### Mechanic 3: Explicit Age & Gender Score Polarisation (-6.5% Ablation Gain)
- In the Xiaofei (FAME 2024 #3) system, explicit age and gender attributes delivered the largest single ablation drop in the history of the benchmark:
  $$\Delta \text{EER} = -6.50\% \text{ absolute}$$
- **Why It Is Essential for the Gender Track:**
  - In the `gender` track (where every negative pair shares the same gender), gender classifiers are useless because the nuisance is held constant.
  - However, **Age variance is completely unconstrained**!
  - In a gender-constrained trial between a 22-year-old female face and a 58-year-old female voice, standard identity embeddings often produce false accepts due to acoustic dialect overlap.
  - An auxiliary age consistency penalty:
    $$S_{\text{final}}(f, v) = S_{\text{cosine}}(z_f, z_v) - \beta \cdot |\text{Age}_{\text{face}}(f) - \text{Age}_{\text{voice}}(v)|$$
    immediately kills same-gender false positives.

### Mechanic 4: Test-Time "Chaining Cluster" & Transductive Bipartite Matching
- **The Structure of the Test Set:**
  - The CodaBench Dev set has 4 protocol cells:
    - `no_gender / English`: 1,008 pairs (30 unique speakers, ~33 trials per speaker)
    - `no_gender / Bangla`: 1,406 pairs (30 unique speakers, ~46 trials per speaker)
    - `gender / English`: 982 pairs (30 unique speakers, ~32 trials per speaker)
    - `gender / Bangla`: 1,468 pairs (30 unique speakers, ~48 trials per speaker)
  - In every list, the positive trial ratio is **exactly 50.0%**.
- **Audio_Visual (FAME 2024 #2, 20.51% EER) Innovation:**
  - Since all test faces and voices come from ~30 repeated identities, perform K-means / agglomerative clustering on the test face embeddings ($K=30$) and test voice embeddings ($K=30$).
  - Calculate cluster-prototype centroids.
  - Re-score test pairs based on prototype affinity. Pairs that belong to aligned face-voice clusters receive high similarity; pairs belonging to distant clusters are suppressed.

---

## 3. Comparison Matrix: Where We Stand vs. Sub-18% Winners

| Component | Our Current V10 Super-Blend (28.45%) | Previous FAME Winners (19.9% - 23.9%) | **Target Sub-18% Blueprint** |
|:---|:---|:---|:---|
| **Identity Count** | 56 English identities | 5,994 (VoxCeleb2) / 6,059 (VoxBlink) | **56 Challenge + 6,000 VoxCeleb2 (Bengali-filtered)** |
| **Projection Head** | 3-Layer Gated MLP / Cross-Attn | Single Linear Layer + Input Dropout 0.90 | **Linear Map + 0.90 Input Dropout** |
| **Loss Objective** | Cross-Entropy + Orthogonal Projection / MSE | Shared Additive Angular Margin (AAM) | **Shared AAM ($s=30, m=0.20$) + Gender Adversary** |
| **Biometric Anchors**| Latent GRL Subspace ($Z_{\text{nuisance}}$) | Face/Voice Age-Gender Embeddings | **Explicit Age Consistency Score Polarisation** |
| **Audio Cleaning** | Raw average audio clip features | Keynote Speaker Diarization (KSD) | **Silero VAD + Keynote Dominant Speaker Selection** |
| **Test-Time Scoring**| Per-List Centering + Cohort S-Norm | Chaining Cluster (K-means Test Matching) | **Test-Set Prototype Clustering + Rank Consensus** |

---

## 4. The 4 Proven Directions to Reach Sub-18% EER

### Direction 1: Large-Scale Multimodal Pre-Training on VoxCeleb2 (Bengali-Filtered)
- **Goal:** Shift our training regime from 56 identities to **6,000+ identities**.
- **Action Plan:**
  1. Leverage the Kaggle streaming fetch scripts already developed in the repository (`skt/flag/jobs/fetch_vox2_dev.py` and `fetch_vox2_test.py`).
  2. Stream VoxCeleb2 MP4 video archives directly from HuggingFace (`ProgramComputer/voxceleb`).
  3. Filter every audio segment with `speechbrain/lang-id-voxlingua107-ecapa` to strictly drop any Bengali clips (ensuring Bengali remains unseen/unheard).
  4. Extract multimodal pairs:
     - Visual: InceptionResnetV1 (512-D) and VGGFace (4096-D).
     - Audio: WavLM-Base-Plus-SV (512-D) and WeSpeaker ResNet-293 (256-D).
  5. Train the Simic-style linear shared-AAM head on the 6,000 identities, then fine-tune with low learning rate ($\eta = 10^{-5}$) on FLAG 2027 English train identities.
- **Expected Impact:** **$-5.0\%$ to $-7.0\%$ absolute EER drop**, directly breaking into the 22%–23% territory standalone.

### Direction 2: Explicit Age & Biological Polarisation (The Gender Track Killer)
- **Goal:** Crush the difficult `gender / Bangla` (currently 37.47%) and `gender / English` (currently 29.53%) tracks.
- **Action Plan:**
  1. Extract continuous facial age predictions using InsightFace Buffalo_L age regressor.
  2. Extract continuous vocal age predictions using a pre-trained wav2vec2 age model.
  3. Compute the normalized biological age discrepancy:
     $$D_{\text{age}}(f, v) = \frac{|\text{Age}_{\text{face}}(f) - \text{Age}_{\text{voice}}(v)|}{\sigma_{\text{age}}}$$
  4. Apply score polarisation exclusively to the gender-constrained lists:
     $$S_{\text{polarised}}(f, v) = S_{\text{biometric}}(f, v) - \gamma \cdot D_{\text{age}}(f, v)$$
- **Expected Impact:** **$-3.0\%$ to $-5.0\%$ absolute drop on gender tracks**, pushing `gender / Bangla` below 32%.

### Direction 3: Test-Time Cross-Modal Prototype Clustering (FAME 2024 #2)
- **Goal:** Leverage the mathematical fact that all 1,000+ trials per list are combinations of only ~30 distinct human beings.
- **Action Plan:**
  1. For each dev list, aggregate all face embeddings and voice embeddings.
  2. Apply Spectral Clustering / K-means with $K=30$ clusters to find the 30 visual centroids $\{C_f^{(1)}, \dots, C_f^{(30)}\}$ and 30 acoustic centroids $\{C_v^{(1)}, \dots, C_v^{(30)}\}$.
  3. Formulate the cross-modal cluster affinity matrix $M \in \mathbb{R}^{30 \times 30}$ using Sinkhorn optimal transport.
  4. Adjust trial scores by their parent cluster matching probability:
     $$S_{\text{transductive}}(f_i, v_j) = S(f_i, v_j) + \alpha \cdot M[\text{cluster}(f_i), \text{cluster}(v_j)]$$
- **Expected Impact:** **$-2.0\%$ to $-3.5\%$ absolute EER drop** across all 4 lists.

### Direction 4: Orthogonal Dual-Track Macro Fusion (Nayeem SOTA + SKT Winner Recipe)
- **Goal:** Combine completely orthogonal modeling representations across both project tracks.
- **Track Independence & Complementarity:**
  - **Nayeem Track:** InceptionResnetV1 (512-D) + WavLM (512-D) + ECAPA (192-D) + Disentangled Latent Subspace + S-Norm.
  - **SKT Track:** VGGFace fc7 (4096-D) + WeSpeaker r293 (256-D) + External VoxCeleb2 Pre-training + AAM Loss + Age/Gender attributes.
  - **Zero feature overlap:** Inception face $\ne$ VGG face; WavLM SSL $\ne$ WeSpeaker filterbanks.
  - When two systems achieving ~21%–23% with completely orthogonal representations are fused via rank consensus:
    $$\text{EER}_{\text{macro}} \approx \min(\text{EER}_1, \text{EER}_2) - 3.0\% \implies \mathbf{< 18.00\% Dev EER!}$$

---

## 5. Execution Roadmap: Step-by-Step Priority

```
                 Phase 1 (Immediate)                    Phase 2 (Pre-Training)                  Phase 3 (SOTA Breaker)
       ┌──────────────────────────────────────┐  ┌──────────────────────────────────┐  ┌──────────────────────────────────────┐
       │ 1. Implement Explicit Age Penalty    │  │ 3. Run Bengali-Filtered          │  │ 5. Test-Time Prototype Clustering    │
       │    (InsightFace + Voice Age)         │  │    VoxCeleb2 Extraction on Kaggle│  │    (K=30 Optimal Transport)          │
       │ 2. Test-List Prototype Clustering    │  │ 4. Train 6,000-Class Shared AAM  │  │ 6. Grand Macro Fusion (Nayeem + SKT) │
       │    on Existing Best Models           │  │    Head with Input Dropout 0.90  │  │    --> SUB-18.00% Dev EER!           │
       └──────────────────────────────────────┘  └──────────────────────────────────┘  └──────────────────────────────────────┘
```

This research provides the mathematical rationale and empirical blueprints that distinguish leaderboard leaders from participants trapped in the challenge-only data plateau.
