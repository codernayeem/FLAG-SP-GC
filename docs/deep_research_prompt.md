# Deep Research Prompt — FLAG 2027 (Face-Voice Association across Languages and Gender)

> Paste everything below the line into a deep-research tool (ChatGPT Deep Research, Gemini Deep Research, Perplexity, Claude Research).

---

## Role

You are a senior research engineer in cross-modal biometrics: face-voice association, speaker verification, face recognition. I am competing in the **FLAG 2027 Grand Challenge (ICASSP 2027)**. The official baseline sits at **36.92% overall EER on dev**. I want a big jump on the leaderboard, not a 1–2 point tweak. Research the literature and past challenge solutions, then give me a ranked, evidence-backed plan I can implement on **Kaggle GPUs** and submit to **CodaBench**.

**Citation rule:** cite every claim with a real, checkable source (arXiv ID, DOI, GitHub repo, or challenge leaderboard URL). If you cannot find a source, write "unverified" and don't make one up. Where the evidence is thin, say so. Primary references to start from:

- Evaluation plan: arXiv 2609.17913
- Challenge site: <https://mavceleb.github.io/dataset/competition.html>
- CodaBench competition 18062
- FOP code: <https://github.com/msaadsaeed/FOP>

## 1. Task and metric (verified from the official repo)

- **Task.** Given one (face image, voice clip) pair, output a score for "same identity". Train and test speakers are disjoint.
- **Four EERs, averaged into the overall score:**
  - no_gender / English (heard)
  - no_gender / Bengali (unheard)
  - gender / English (heard)
  - gender / Bengali (unheard)
- **Gender lists.** Negatives are always the same gender as the positive.
- **Score direction.** The official scorer calls `sklearn.metrics.roc_curve(gt, -score)` and gets EER via `brentq`. So a **lower score means "same person"**: submit distances, or negated similarities.
- **Per-list scoring.** EER is computed per list, so only the ranking within each list matters. Any per-list score normalisation is free.
- **Submission format.** A zip containing `no_gender/` and `gender/`, each holding `sub_score_v4_English_heard.txt` and `sub_score_v4_Bangla_unheard.txt`. Each line is `<pair_id> <score>`.

**Baseline: FOP (Fusion and Orthogonal Projection, ICASSP 2022).**

- Inputs are pre-extracted features:
  - Face: VGGFace fc7, 4096-d (Keras, 224×224, BGR with VGGFace channel means)
  - Voice: ECAPA-TDNN, 192-d (`yangwang825/ecapa-tdnn-vox2`, 16 kHz)
- Each modality goes through one FC layer + BatchNorm + ReLU + Dropout(0.5) to 128-d, then L2-normalisation and gated fusion.
- Loss is CE (70 classes) plus α·OPL (α = 2). Adam, lr 1e-5, weight decay 0.01, batch 128, early stopping.
- The score is the L2 distance between the face and voice branch embeddings.

| Split | Std-En | Std-Bn | Gender-En | Gender-Bn | Overall |
|---|---:|---:|---:|---:|---:|
| Dev | 32.54 | 38.12 | 32.99 | 44.01 | 36.92 |
| Eval | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |

## 2. Our dataset (MAV-Celeb v4, English–Bengali), profiled locally

**Overall.**

- 100 celebrities: 57 male, 43 female, mostly South Asian public figures.
- Clips come from YouTube interviews, talk shows and TV debates, with noise, music, overlapping speech, compression and motion blur.
- Every speaker has videos in both languages.
- Face/voice pairs are made from **one frame per second of active speech**, paired with that audio segment.
- On disk: 22,713 files, 2.8 GB.

**Train (English only).**

- 70 identities (40 male, 30 female; gender metadata is provided as a CSV).
- 6,485 pairs, **all positive** (there are no negative pairs; you have to build them).
- Pair list format: `<pair_id> 1 voices/English/idXXX/NNNNN.wav faces/English/idXXX/NNNNN.jpg idXXX <class_idx>`.
- Samples per identity are badly imbalanced: from 2 to 226, median about 88.
- **There is no Bengali training data.** Bengali is truly "unheard".

**Dev.**

- The 30 held-out identities: about 17 male and 13 female, inferred from the totals.
- Labels are **hidden**; you only get feedback through CodaBench scores.

| List | Pairs | Unique faces | Unique voices | Max voice reuse |
|---|---:|---:|---:|---:|
| gender / English | 982 | 938 | 791 | 7 |
| gender / Bangla | 1,468 | 1,407 | 1,210 | 5 |
| no_gender / English | 1,008 | 983 | 822 | 8 |
| no_gender / Bangla | 1,406 | 1,358 | 1,169 | 6 |

- **Identical embeddings are shared across lists:**
  - English: 26 faces and 98 voices shared between the gender and no_gender lists
  - Bangla: 74 faces and 179 voices shared between the gender and no_gender lists
  - 38 face embeddings shared between the English and Bangla lists
- The same 30 identities appear in all four lists.
- The eval phase (released 11 Nov) will presumably have the same structure but new, unlabelled pairs.

**Raw media.**

- Faces: every JPEG is 224×224 RGB. They are **loose, unaligned face crops** that include hair, shoulders, microphones and some partial occlusion. They are **not** 5-point aligned 112×112 ArcFace crops.
- Audio: 16 kHz mono WAV. Duration percentiles (5th / 50th / 95th):

  | Split | 5th | 50th | 95th |
  |---|---:|---:|---:|
  | Train | 2.4 s | 5.4 s | 19.8 s |
  | Dev English | 2.3 s | 5.9 s | 16.4 s |
  | Dev Bangla | 2.2 s | 4.6 s | 14.0 s |

- There are no zero-vector (failed) rows in the provided features.
- Raw media is available, so I can re-extract features with any encoder.

**Rules.**

- Pretrained face and voice encoders are allowed but must be disclosed.
- Extra data and models must be reported honestly.
- **No manual labelling of test data.**
- Don't link subjects to external identity sources, and don't search for personal information.
- Report per-language and per-gender results and biases.
- A 2-page ICASSP system description and working code are required.

**Submission budget.**

- Progress phase until 10 Nov 2026: 15 submissions/day, 150 in total.
- Evaluation phase 11–18 Nov 2026: **15 submissions in total**.
- Results are announced 23 Nov.

**Compute.**

- Kaggle notebooks driven through the Kaggle API (`kaggle kernels push`).
- GPUs: T4 ×2 or P100, 16 GB VRAM each.
- Sessions of up to about 12 h, and about 30 GPU-h per week.
- About 20 GB of working disk. Internet can be enabled.
- The dataset will be uploaded as a private Kaggle Dataset.
- Weights must come from HF Hub, Kaggle Models, GitHub releases or pip.

## 3. Research questions (answer every one)

1. **Prior art from FAME 2024, FAME 2026 and the MAV-Celeb papers.** What did the top teams do, and what EERs did they get? Cover:
   - which encoders they used
   - which losses
   - score post-processing
   - any test-time or transductive tricks

   Give a table: team/paper → method → reported EER (per condition if available) → source link. Say which ideas transferred from v1 (English–Urdu) and v3 (English–German) to unheard-language conditions.

2. **Face encoder upgrade.** Compare ArcFace/AdaFace/TopoFace (IR-50/IR-101, e.g. InsightFace `buffalo_l` / `antelopev2`), FaceNet, CLIP/SigLIP/EVA-CLIP, DINOv2 and face-specific ViTs. Cover:
   - The **detection and alignment pipeline** needed for these loose 224×224 crops: RetinaFace/SCRFD/MTCNN, then 5-point alignment to 112×112, including what to do when detection fails.
   - Test-time flip augmentation.
   - Whether the extra context (hair, clothing) carries identity signal worth keeping, e.g. by fusing an aligned-crop embedding with a whole-image embedding.

3. **Voice encoder upgrade.** Compare ECAPA vs. WavLM-Large / WavLM-SV, ResNet-34/221/293, CAM++, ERes2Net (WeSpeaker, 3D-Speaker), TitaNet, and multilingual SSL models (XLS-R, MMS, w2v-BERT 2.0).
   - Which models or layers give the most **language-invariant** identity information (timbre, pitch, formants) as opposed to linguistic content? Prefer models trained on multilingual speaker data (VoxCeleb plus CN-Celeb, VoxBlink, or similar).
   - Is concatenating several encoders per modality worth it?
   - Cover VAD and handling of short clips (2 s) and long clips (20 s): crop vs. segment-and-average.

4. **Language-invariant voice representations when training data is English-only.** Cover:
   - projecting out language or content subspaces
   - unsupervised domain adaptation on the unlabelled Bengali dev/eval audio: per-list mean-centring and whitening, CORAL, adaptive BN, self-training / pseudo-labels
   - prosody and timbre features

   For each technique, say whether the rules allow using unlabelled test inputs, and quote the rule text or organiser clarifications.

5. **Beating the gender-constrained track.** The Bengali gender-constrained condition is the worst one, at 44% dev EER. Gender is currently a shortcut the model leans on. Cover:
   - same-gender hard-negative mining during training
   - gender-adversarial training (gradient reversal) or gender-subspace removal
   - gender-conditional score normalisation using predicted gender, since each gender-list pair is within one gender
   - what the literature reports on the gap between the gender-constrained and standard tracks

6. **Cross-modal learning with only 70 identities.** Compare:
   - FOP / OPL
   - CLIP-style symmetric InfoNCE
   - AM-/AAM-softmax with **shared class proxies across modalities**
   - triplet or circle loss with hard mining
   - cross-modal distillation
   - light heads (MLP or adapter) on frozen encoders vs. partial fine-tuning

   Also cover regularisers against overfitting to 70 identities, handling the 2–226 class imbalance (identity-balanced sampling), and frame- and segment-level augmentation, which is possible because each identity has many frames and clips.

7. **External data.** Is VoxCeleb1/2 (face + voice, 6k+ identities) or the other MAV-Celeb splits (v1, v3) usable under the rules?
   - How much does pretraining face-voice association on VoxCeleb2 typically help? Look at SSNet, SBNet, "Seeing Voices and Hearing Faces", "Learnable PINs", and more recent face-voice matching work from 2023–2026.
   - Cover licensing and ethics constraints.
   - Check whether it's practical on Kaggle, e.g. existing Kaggle datasets or pre-extracted embeddings.

8. **Scoring and post-processing (cheap, and often big).** Cover:
   - cosine vs. L2 scoring
   - score normalisation: Z/T/S-norm and adaptive S-norm, with a cohort drawn from the 70 training identities and/or unlabelled samples of the same list
   - per-list centring and whitening, and LDA/PLDA on the joint space
   - k-reciprocal / query-expansion re-ranking across modalities
   - **transductive structure:**
     - each list holds about 30 identities, voices are reused up to 8 times, and identical embeddings are shared across lists
     - cluster faces and voices within a list (and possibly across lists) into identities
     - match voice clusters to face clusters, e.g. with Hungarian assignment on centroid similarity
     - blend the cluster-level score with the pair-level score

   Evaluate honestly whether each of these follows the rules. Fully automatic unsupervised use of the test inputs is not manual labelling, but check the wording and any organiser FAQ.

9. **Ensembling and calibration** of several encoders and heads under EER. Cover rank-averaging vs. z-score fusion vs. logistic-regression fusion. How do I fit the fusion weights without dev labels? Options include leave-identities-out CV on the training set and pseudo-labels.

10. **Offline validation.** Dev labels are hidden and submissions are limited. Design a local validation protocol that tracks the CodaBench EER:
    - hold out, say, 15–20 of the 70 training identities, gender-stratified
    - build standard and gender-matched pair lists that copy the official construction and positive rate
    - find some proxy for the "unheard" shift, e.g. cross-video pairs, or noise and channel augmentation

## 4. Required output

1. **Executive summary.** The 3 most likely routes to under 25% overall EER, and to under 20% if any exist, each with a realistic range of expected gains.
2. **Ranked technique table.** Columns: technique · expected Δ EER per condition (Std-En / Std-Bn / Gen-En / Gen-Bn) · evidence (with links) · implementation cost (hours) · Kaggle GPU-hours · rule risk (low/med/high).
3. **Recommended pipeline.** Concrete choices:
   - encoders, with exact HF/pip/GitHub model IDs and checkpoints
   - face detection and alignment
   - VAD and audio cropping
   - head architecture, loss and hyperparameters
   - scoring and post-processing, and the **direction of the submitted score** (lower = same)
4. **Kaggle execution plan.**
   - Notebook A extracts and caches embeddings for every encoder into a Kaggle Dataset.
   - Notebook B trains heads from the cached embeddings and writes submission zips.
   - Give time and VRAM estimates per encoder for about 6.5k training clips and about 4.9k dev pairs (roughly 4.3k unique voices and 4.7k unique faces).
   - Give dependency pins compatible with the current Kaggle Python image (torch 2.x, CUDA 12).
5. **Submission schedule.**
   - An ablation order that fits 15 submissions/day and 150 in total.
   - A strategy for the 15 evaluation-phase submissions: what to lock in before 11 Nov, and how to avoid overfitting to dev.
6. **Risks and pitfalls:**
   - reversing the score direction
   - misaligned pair rows or keys
   - face-detection failures on unaligned crops
   - dev overfitting
   - rule violations

   Also give a checklist of what the 2-page system description must report: encoders, extra data, per-language and per-gender results, limitations and bias.

Be concrete and quantitative. Prefer methods proven on MAV-Celeb or on VoxCeleb-based face-voice benchmarks over generic ideas.
