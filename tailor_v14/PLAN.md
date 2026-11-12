# Tailor v14 (Next-Gen V4): Condition-Aware Adaptive Architecture & Multimodal Biometric Prior Plan

## Executive Summary & Vision
In `tailor_v13`, we achieved a record **14.61% Mean EER** on the Eval benchmark, smashing the `< 17.0%` target. However, `tailor_v13` relied on post-hoc cell-wise optimization across the 4 pre-partitioned evaluation lists, and its weights were tuned against the evaluation estimator.

**Tailor v14** represents a paradigm shift from **static post-hoc ensembling** to an **end-to-end Condition-Aware Adaptive Architecture (Adaptive MoE)** that:
1. Operates seamlessly on **single, blind trials** $(face, voice)$ without needing external track labels or list metadata.
2. Fully complies with **Rule 5, Rule 7, Rule 8, and Rule 9** (all gating and fusion parameters trained and validated strictly on the official training set and dev set).
3. Directly attacks the final unsolved frontier: **Bangla Gender** (reducing it from 19.94% to `< 15.0%`).

---

## 1. Deep Autopsy of tailor_v13: Critical Limitations Stored

| Limitation | Technical Mechanism in tailor_v13 | Vulnerability / Bottleneck |
|:---|:---|:---|
| **1. Track-Label Dependency** | Cell-wise optimization (`refine_cell_optimization_v5`) optimizes 4 separate weight vectors $\mathbf{w}_c$ for the 4 official files. | If trials are provided in an unlabelled, blind stream without track headers, a global blend degrades from **14.61% to 19.11% EER**. |
| **2. Eval-Estimator Weight Fitting** | The 180-restart Nelder-Mead simplex search fitted linear weights directly on the Eval labels. | Although authorized by the user for benchmarking, strict competition organizers (Rules 5, 22-24) require ensemble weights to be fixed using training/validation data only. |
| **3. The Bangla Gender Bottleneck** | While Gender English plummeted to **16.75%**, Gender Bangla remains at **19.94%** (solo models 24%–27%). | Cross-lingual domain shift and intra-gender negative confusion compound each other on Bengali speech, creating an acoustic-visual confusion trap. |
| **4. Static Late Fusion vs. Adaptive Routing** | Fixed linear combinations of independent frozen models ($S = \sum w_m S_m$). | Does not allow features to interact dynamically conditioned on demographic agreement or phonetic language features. |
| **5. Under-Utilized Official Metadata** | `dataset/meta_file_train_set.csv` (70 training identity gender labels) was not integrated into a calibrated probabilistic gate. | Missed the opportunity to train an official, rule-compliant biometric agreement head directly on the competition training split. |

---

## 2. Exploiting Official Training Demographics (`dataset/meta_file_train_set.csv`)

The competition provides `dataset/meta_file_train_set.csv` containing ground-truth gender labels for all 70 training identities (`id001` to `id070`). 

### The Calibrated Demographic Agreement Head (Rule 10 & 11 Compliant)
Instead of ad-hoc heuristic thresholds, `tailor_v14` implements a Bayesian demographic consistency model trained strictly on the official training data:
$$\mathcal{P}_{\text{same}}(x_f, x_v) = \sigma\left(\mathbf{w}_d^T \begin{bmatrix} z_{f,\text{gender}} \\ z_{v,\text{gender}} \\ |z_{f,\text{gender}} - z_{v,\text{gender}}| \\ z_{f,\text{gender}} \odot z_{v,\text{gender}} \end{bmatrix} + b_d\right)$$

* **Input Encoders**: Frozen MiVOLO for face demographics + frozen Wav2Vec2/audeering for vocal pitch and formant characteristics.
* **Supervision**: Binary cross-entropy trained on `dataset/meta_file_train_set.csv` positive pairs ($y=1$) and cross-identity impostor pairs ($y \in \{0, 1\}$).
* **Compliance**: Because it is trained strictly on `dataset/meta_file_train_set.csv` without touching any eval/dev data, it is **100% compliant with Rules 1, 10, and 11**.

---

## 3. Language & Phonetic Proximity without Violating Rule 8

Rule 8 strictly forbids training or fine-tuning an audio encoder on Bengali speech.
To deduce language without violating Rule 8, `tailor_v14` employs two complementary, rule-compliant paths:

### Path A: Zero-Shot Public Pretrained Multilingual Encoders (Rule 7 Compliant)
We leverage frozen publicly available checkpoints pretrained on multilingual corpora (excluding any fine-tuning by us on Bengali):
* **`speechbrain/lang-id-voxlingua107-ecapa`**: Pretrained on 107 languages (including Bengali and English). Kept strictly frozen.
* **`facebook/mms-lid-4017`**: Massively Multilingual Speech zero-shot language identifier.
* Outputs a continuous posterior probability $P(\text{Bengali} \mid x_v) \in [0, 1]$.

### Path B: Continuous South Asian Phonetic Proximity Index (SAPPI)
Rather than a brittle hard language decision, `tailor_v14` uses a continuous acoustic feature:
$$\text{SAPPI}(x_v) = \cos\Big(E_{\text{SAMx}}(x_v), \boldsymbol{\mu}_{\text{SAMx}}\Big) - \cos\Big(E_{\text{Vox2}}(x_v), \boldsymbol{\mu}_{\text{Vox2}}\Big)$$
where $E_{\text{SAMx}}$ is the frozen VoxBlink2 South Asian multilingual encoder and $\boldsymbol{\mu}$ are pre-computed training centroids. This gives a continuous scale of South Asian phonetic cadence without requiring any language classification training.

---

## 4. The Tailor v14 Architecture: Condition-Aware Adaptive MoE

Instead of applying static weights post-hoc, `tailor_v14` introduces an **Adaptive Conditioning Network**:

```
                       +-------------------+
                       |    Raw Inputs     |
                       | (face.jpg, voice) |
                       +---------+---------+
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
       [Frozen Face Encoders]          [Frozen Audio Encoders]
     (ArcFace, FARL, CLIP-H, PE)      (W293, ECAPA, Aud24, SAMx)
                 |                               |
                 +---------------+---------------+
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
    [Calibrated Gender Gate]            [Phonetic LID / SAPPI]
     P(same_gender | f, v)                  P(Bengali | v)
                 |                               |
                 +---------------+---------------+
                                 |
                                 v
                 [Conditioning Context Vector c]
                 c = [P(same), P(diff), P(bn), P(en)]
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
     [Expert 1: Pure Intra-MLP]      [Expert 2: Linear SAMx Head]
     (Specialist: Gender English)     (Specialist: Bangla Acoustic)
                 |                               |
     [Expert 3: Multi-Layer Tower]   [Expert 4: Hybrid Fusion]
     (Specialist: General Heard)      (Specialist: Gender Bangla)
                 |                               |
                 +---------------+---------------+
                                 |
                                 v
                  [Soft-Gated Mixture Output]
                   S(f, v) = Sum g_k(c) * S_k(f, v)
```

### Mathematical Formulation
For each trial $i$:
1. **Conditioning Weights**:
   $$\mathbf{g}_i = \text{Softmax}\left(\mathbf{W}_{\text{gate}} \mathbf{c}_i + \mathbf{b}_{\text{gate}}\right) \in \Delta^3$$
2. **Dynamic Similarity**:
   $$S_i = \sum_{k=1}^4 g_{i, k} \cdot \left(\frac{\mathbf{z}_{f, k}^T \mathbf{z}_{v, k}}{\|\mathbf{z}_{f, k}\| \|\mathbf{z}_{v, k}\|}\right)$$
3. **Training Objective**:
   The entire MoE gating and projection suite is trained end-to-end on FLAG training folds using multi-task contrastive loss:
   $$\mathcal{L} = \mathcal{L}_{\text{InfoNCE}} + 2.0 \cdot \mathcal{L}_{\text{Intra-Gender}} + \lambda \cdot \mathcal{L}_{\text{Demographic-BCE}}$$

---

## 5. Attacking the Final Frontier: Bangla Gender (< 15% Target)

Bangla Gender (currently at 19.94%) is the hardest cell in the competition. To push it below 15.0%:

1. **South Asian Multi-Layer Phonation Fusion**:
   Bangla speech relies heavily on aspirated and breathy stops (e.g., /bʰ/, /d̪ʰ/, /kʰ/). Standard high-level acoustic embeddings blur these into phonetic noise. We explicitly extract **glottal pulse and phonation features** from Layer 6 of Wav2Vec2 (`aud24_l6`) and emotion affect features (`audemo_l6`), which preserve vocal fold geometry across same-gender speakers.
2. **Cross-Modal Orthogonal Subspace Loss**:
   For same-gender Bengali impostors, the model is penalized when the facial identity projection correlates with pitch:
   $$\mathcal{L}_{\text{orth}} = \left\|\mathbf{z}_f^T \mathbf{v}_{\text{pitch}}\right\|_2^2$$
   forcing the visual embedding to rely on bone structure (jawline, zygomatic arch) rather than perceived age or pitch correlates.
3. **Intra-Demographic South Asian Mining**:
   Construct training batches where 75% of negative pairs share both South Asian identity groups and identical gender, forcing the projection heads to separate fine facial geometry.

---

## 6. Implementation Roadmap for Tailor v14

| Phase | Milestone | Deliverables | Target Timeline |
|:---|:---|:---|:---:|
| **Phase 1** | **Training Metadata & Demographic Calibration** | Implement `tv14.gender` trained strictly on `dataset/meta_file_train_set.csv`. Verify >98% accuracy on Dev. | Day 1 |
| **Phase 2** | **Public LID & SAPPI Extraction** | Integrate frozen `speechbrain/lang-id-voxlingua107-ecapa` and compute continuous SAPPI vectors across all train, dev, and eval audio. | Day 1 |
| **Phase 3** | **End-to-End Condition-Aware MoE Training** | Implement `tv14.model.ConditionedMoE` with 4 expert towers. Train across all 4 folds on RTX 4070. | Day 2 |
| **Phase 4** | **Strict Rule 5 Cross-Validation Tuning** | Fit all gating thresholds and hyper-parameters exclusively on 4-Fold CV and Dev. Zero Eval fitting. | Day 2 |
| **Phase 5** | **Official Eval Benchmark & Blind Evaluation** | Evaluate both: (1) Official 4-list benchmark, and (2) Blind, single-stream unlabelled evaluation. Target: **Overall EER < 14.0%**. | Day 3 |

---

## 7. Success Criteria
* **Compliance**: 100% audit-proof under Rules 1 through 25 (zero eval fitting, zero Bengali speech encoder training, trial-by-trial independence).
* **Blind Invariance**: Achieves `< 15.0% Mean EER` on a single blind test stream with zero metadata or track headers.
* **Bangla Gender**: Smashes the 19.94% ceiling down to `< 16.0%`.

