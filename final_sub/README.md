# Face-voice association system for FLAG 2027

A face-voice association system for the FLAG 2027 challenge. A face and a voice are each represented by frozen
pretrained encoders. Two linear towers map them into a shared 256-d space, trained with a multi-positive supervised
contrastive loss. The score of a trial is the cosine similarity of the two embeddings plus two fixed attribute-agreement
terms (gender, age) on unconstrained lists. All four challenge evaluation lists use the same trained model.

System description paper: `system_description.pdf`.

---

## Layout

```
configs/system.yaml         Frozen encoders, model architecture, training schedule, and scoring settings
configs/sweep.yaml          Candidate hyperparameter grid and ablation definitions for sensitivity sweep
checkpoints/model.pt        Trained two-tower checkpoint + configuration + scoring statistics (SHA256SUMS)
resources/                  VoxBlink2 segment list (parquet) and South Asian identity groups (txt)
fvmatch/download/           Dataset download scripts: public archives and YouTube media downloaders
fvmatch/extract/            Frozen feature extraction pipeline (extractors, caches, and attribute predictors)
fvmatch/data.py             Training rows, identity tables, and embedding banks
fvmatch/model.py            The two linear projection towers
fvmatch/train.py            Training loop with multi-positive supervised contrastive loss
fvmatch/split.py            Held-out validation partition (502 identities) and synthetic challenge trial lists
fvmatch/validate.py         Validation evaluation and reporting
fvmatch/sweep.py            Validation hyperparameter search and LaTeX table generation
fvmatch/score.py            Trial scoring function with demographic agreement
fvmatch/system.py           Checkpoint I/O and evaluation list scorer
fvmatch/submit.py           List registration, feature extraction, and CodaBench submission packaging
scripts/                    Sequential shell pipeline (00 through 06)
results/validation_report.csv          Validation EER per dataset and speech condition
results/config_validation.csv          Summary table of validation EER across candidate settings (3 seeds)
results/config_validation_runs.csv     Every individual run (63 total) of the validation hyperparameter study
submission/eval_submission.zip         Official evaluation lists scored by this system (mean EER 13.82%)
system_description.pdf                 System description paper
```

---

## Setup

* Python 3.12
* One CUDA GPU (12 GB VRAM is sufficient)
* ~25 GB of system RAM for training

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install "git+https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188" --no-deps
export FVM_DATA=/path/to/data     # all downloads, features, and outputs go below this directory
```

The VoxBlink2 SimAM-ResNet100 ONNX checkpoint (`voxblink2_samresnet100_ft.onnx`, WeSpeaker pretrained model)
goes to `$FVM_DATA/models/wespeaker_vb2/`. Its SHA256 is verified on load. All other pretrained weights are
fetched automatically on first use from the Hugging Face Hub, GitHub releases, or PyPI, pinned to exact revisions.

---

## Reproduction Paths

There are two ways to reproduce the system:

* **Path A (pre-extracted features, recommended for organizers):**  
  Download our pre-extracted feature bundle (~12 GB compressed). This skips downloading hundreds
  of gigabytes of raw YouTube videos and 12+ hours of GPU feature extraction. You can then run
  **Sensitivity Sweep (Step 3)**, **Training (Step 4)**, and **Validation (Step 5)** directly.
* **Path B (full pipeline from raw media):**  
  Download raw media archives and YouTube clips (**Step 1**), extract representations using the 14 frozen
  pretrained models (**Step 2**), then proceed through sensitivity sweep, training, and evaluation.
* **Inference only:**  
  If you only want to score trial lists using our submitted checkpoint (`checkpoints/model.pt`), go directly
  to **Step 6 (Inference)**. No training data or training features are required.

---

## Pipeline Overview

| Step | Script | Action | Input Needed | Time (approx.) |
|---|---|---|---|---|
| **0 Features** *(Path A)* | `scripts/00_download_preextracted_embeddings.sh ID` | Downloads pre-extracted features bundle (~12 GB) directly from Google Drive. | Google Drive ID | ~5-10 min |
| **1 Download** *(Path B)* | `scripts/01_download.sh` | Downloads public archives and YouTube video/audio segments. | Internet connection | Several hours |
| **2 Extract** *(Path B)* | `scripts/02_extract.sh` | Extracts features with the 14 frozen models (16 outputs) on GPU; filters Bengali speech. | Raw media | ~12 hours (GPU) |
| **3 Sensitivity Sweep** | `scripts/03_model_selection.sh` | Post-hoc coordinate sensitivity sweep and component ablations on held-out validation set across seeds 0, 1, 2. | Extracted features | ~2 hours (GPU) |
| **4 Train** | `scripts/04_train.sh [out.pt]` | Trains the two linear towers on all training identities using the selected configuration. | Extracted features | ~15 min (GPU) |
| **5 Validate** | `scripts/05_validate.sh` | Retrains on training split without held-out identities and evaluates on the 240 validation lists. | Extracted features | ~5 min (GPU) |
| **6 Submit / Infer** | `scripts/06_submit.sh NAME ROOT out.zip` | Embeds the listed trial files and scores each pair on its own. | `model.pt` + test lists | ~2 min |

---

## Path A: Pre-extracted Feature Bundle

The pre-extracted feature bundle contains all **16 encoder outputs** for the **13 training sources**, plus the pre-extracted evaluation features (`lists_eval`) and filtering logs (`dropped.parquet`). It is **~12.1 GB compressed** (13.35 GB uncompressed, 716 files).

### Bundle Contents & Disk Sizes

| Source Identifier | Source Description | Uncompressed Size | Notes |
| :--- | :--- | :---: | :--- |
| `challenge` | FLAG 2027 official training set (70 identities) | 0.17 GB | Extracted features + metadata |
| `mavv1` | MAV-Celeb v1 | 0.65 GB | Extracted features + metadata |
| `mavv2` | MAV-Celeb v2 | 0.56 GB | Extracted features + metadata |
| `mavv3` | MAV-Celeb v3 | 0.42 GB | Extracted features + metadata |
| `vox1test` | VoxCeleb1 test set | 0.07 GB | Extracted features + metadata |
| `vox2test` | VoxCeleb2 test set | 0.71 GB | Extracted features + metadata |
| `vox2dev_1` .. `_6` | VoxCeleb2 dev (6 shards, 5,988 identities) | 9.67 GB | All non-English + fixed 10% English |
| `voxblink2` | VoxBlink2 filtered subset (9,019 identities) | 1.06 GB | Non-English YouTube segments |
| `lists_eval` | Challenge evaluation set features (2,326 trials) | 0.04 GB | Evaluation features (16 outputs) |
| `raw/challenge/` | `meta_file_train_set.csv` | < 1 MB | Official gender labels for 70 challenge IDs |
| **TOTAL** | **16 encoder outputs, 13 sources + eval** | **13.35 GB** | **~12.1 GB compressed (`.tar.gz`)** |

### Usage

```bash
export FVM_DATA=/path/to/data

# Option 1: Automated download via gdown (provide Google Drive file ID)
bash scripts/00_download_preextracted_embeddings.sh <GDRIVE_FILE_ID>

# Option 2: Manual download and extraction
tar -xzf flag27_features_bundle.tar.gz -C "$FVM_DATA"
```

Once unpacked, you can go to **Step 3 (Sensitivity Sweep)**, **Step 4 (Training)**, or test reproducibility of **Step 6 (Inference)**.

---

## Path B: Full Pipeline from Raw Media

### Step 1: Raw Dataset Downloads (`scripts/01_download.sh`)

We train on the FLAG official training data and public multi-speaker datasets. All downloads are automated and resumable:

| Source | Identities | Unique Faces | Voices (English) | Voices (Other) | Retrieval Source & Method |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FLAG Train** | 70 | 6,041 | 4,029 | 0 | Challenge package placed under `$FVM_DATA/raw/challenge/` |
| **MAV-Celeb v1-v3** | 198 | 128,964 | 19,667 | 21,396 | Organizers' Google Drive (`python -m fvmatch.download.archives`) |
| **VoxCeleb1/2 test sets** | 158 | 39,853 | 36,950 | 2,901 | HF `ProgramComputer/voxceleb` (VoxCeleb2 test), YouTube face tracks (VoxCeleb1 test) |
| **VoxCeleb2 dev** | 5,988 | 492,650 | 66,529 | 426,117 | HF `ProgramComputer/voxceleb` (100% non-English + 10% English) |
| **VoxBlink2 (subset)** | 9,019 | 32,569 | 0 | 32,326 | YouTube segment clips via annotations (`resources/voxblink2_rows.parquet`) |

> **Bengali filtering:** A pretrained language identifier (`speechbrain/lang-id-voxlingua107-ecapa`) was run on
> every external clip, and clips whose top-1 label is Bengali were removed before training: 1,321 clips dropped
> (listed in `dropped.parquet` in each feature folder) and 605,886 external audio clips kept after filtering and
> subsampling. For VoxCeleb2, where face and voice come from the same video, the paired face was removed as well.
> For MAV-Celeb and VoxCeleb1 test, only the Bengali audio clips were dropped, and MAV-Celeb folders marked as
> Bengali in the metadata were skipped. Among the kept clips, the highest Bengali probability is 0.492.
> Assamese (`as`) was left out of the South Asian group selection (`SA_LID`) because it is close to Bengali.
> In VoxBlink2, 183 kept audio segments (187 face crops) carry Whisper `sa` (Sanskrit) tags; none of them has
> Bengali as its top-1 label.

---

### Step 2: Feature Extraction (`scripts/02_extract.sh`)

Every face image and audio clip is embedded using **14 frozen pretrained model checkpoints producing 16 representation outputs** (6 face + 8 voice concatenated per modality for tower training, plus 2 auxiliary attribute outputs for test-time scoring).
Extracted features are stored under `$FVM_DATA/features/<source>/<encoder>/` as `index.parquet` and `emb.npy`.

| Modality | Model / Architecture | Identifier | Dim | Source / Checkpoint | Pretraining Dataset | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **Face** | FaceNet | `facenet` | 512 | `facenet-pytorch==2.6.0` (v2.2.9 weights) | VGGFace2 | Aligned 160$\times$160 |
| | ArcFace ResNet-100 | `arcface_r100` | 512 | InsightFace `antelopev2` (`glintr100.onnx`) | Glint360K | SCRFD aligned 112$\times$112 crop with fixed horizontal-flip feature averaging |
| | FaRL ViT-B/16 | `farl_b16` | 512 | FaRL GitHub release | LAION-Face 20M | Standard 224$\times$224 |
| | OpenCLIP ViT-H/14 | `clip_vith14` | 1024 | HF `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | LAION-2B | Standard 224$\times$224 |
| | Perception-Core ViT-L/14 | `pe_core_l14` | 1024 | timm `vit_pe_core_large_patch14_336.fb` | Web image-text | Standard 224$\times$224 |
| | MetaCLIP 2 bigG/14 | `metaclip2_g14` | 1280 | timm `vit_gigantic_patch14_clip_224.metaclip2_worldwide` | Web image-text | Standard 224$\times$224 |
| **Voice** | WeSpeaker ResNet-293 | `wespeaker_r293` | 256 | HF `Wespeaker/wespeaker-voxceleb-resnet293-LM` | VoxCeleb2 dev | VAD-trimmed speech |
| | WeSpeaker ResNet-34 | `wespeaker_r34` | 256 | HF `Wespeaker/wespeaker-voxceleb-resnet34-LM` | VoxCeleb2 dev | VAD-trimmed speech |
| | SpeechBrain ECAPA-TDNN | `ecapa_sb` | 192 | HF `speechbrain/spkrec-ecapa-voxceleb` | VoxCeleb1+2 | VAD-trimmed speech |
| | WeSpeaker SimAM-ResNet-100 | `vb2_samr100ft` | 256 | WeSpeaker `voxblink2_samresnet100_ft.onnx` | VoxBlink2, VoxCeleb2 | VAD-trimmed speech |
| | wav2vec2 Layer 6 | `aud24_l6` | 1024 | HF `audeering/wav2vec2-large-robust-24-ft-age-gender` | aGender, Common Voice, TIMIT, VoxCeleb2 | Time-averaged layer 6 |
| | wav2vec2 Layer 12 | `aud24_l12` | 1024 | HF `audeering/wav2vec2-large-robust-24-ft-age-gender` | aGender, Common Voice, TIMIT, VoxCeleb2 | Time-averaged layer 12 |
| | wav2vec2 Layer 18 | `aud24_l18` | 1024 | HF `audeering/wav2vec2-large-robust-24-ft-age-gender` | aGender, Common Voice, TIMIT, VoxCeleb2 | Time-averaged layer 18 |
| | wav2vec2 Emotion Layer 6 | `audemo_l6` | 1024 | HF `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | MSP-Podcast | Time-averaged layer 6 |
| **Attributes** | MiVOLO v2 (Face Age/Gender) | `mivolo_v2` | 2 | HF `iitolstykh/mivolo_v2` | Web face data | Predicted age, P(male) |
| | wav2vec2-6 (Voice Age/Gender)| `audeering_age_gender` | 3 | HF `audeering/wav2vec2-large-robust-6-ft-age-gender` | aGender, Common Voice, TIMIT, VoxCeleb2 | Predicted age, P(male) |
| **Preprocessing** | SCRFD 10g Face Detector | `scrfd_10g` | - | InsightFace `buffalo_l` (`det_10g.onnx`) | WIDER FACE | Face detection & 5-point alignment |
| | Silero VAD | `silero_vad` | - | `silero-vad==6.2.3` (`load_silero_vad`) | Silero speech corpus | Voice activity detection & speech trimming |
| | VoxLingua107 ECAPA | `voxlingua107` | - | HF `speechbrain/lang-id-voxlingua107-ecapa` (rev `0253049`) | VoxLingua107 | Language identification & Bengali filtering |

---

### Step 3: Sensitivity Analysis & Validation Sweep (`scripts/03_model_selection.sh`)

All architecture choices, loss parameters and training hyperparameters (256-d, $p_{\text{in}}=0.7$, $\tau=0.05$, batch 512, 1,000 updates of a 4,000-step cosine schedule) were chosen during development on the 502 held-out validation identities (240 lists, seeds 0, 1, 2). `scripts/03_model_selection.sh` runs a post-hoc sweep and ablations around this fixed configuration (`configs/system.yaml`): each setting is changed one at a time, with seeds 0, 1 and 2, to check that the selected setting is stable (mean validation EER 11.12%, seed std 0.17%) and that no single change improves on it by more than the seed noise:
* **Validation split:** 502 training identities are held out (gender-stratified across sources). 240 synthetic challenge-style trial lists (20 lists $\times$ 200 pairs per condition and track) are scored by equal error rate (EER) with seeds 0, 1 and 2.
* **Features:** face recognition models (FaceNet, ArcFace), FaRL and image-text models (OpenCLIP ViT-H/14, MetaCLIP 2, PE-Core) for faces; speaker models (WeSpeaker ResNet-293/34, ECAPA-TDNN, SimAM-ResNet-100) and wav2vec2 layers (age/gender model layers 6, 12, 18; emotion model layer 6) for voices. Concatenated, this gives 4,864 face and 5,056 voice input dimensions.
* **Dropout and schedule:** input dropout $p_{\text{in}}=0.7$; linear warmup over 200 updates and a cosine schedule over 4,000 steps, stopped after 1,000 updates (the learning rate goes from $10^{-3}$ to $0.895\times 10^{-3}$).
* **Batches:** 512 identities per batch; batch size 512 and embedding size 256 fit in 12 GB of GPU memory. A hard batch is one anchor identity and its 63 nearest same-gender identities, 8 samples each.
* **Demographic weights:** $w_g=0.06$, $w_a=0.01$ on no_gender lists (chosen on the validation split); 0 on gender lists, since gender agreement carries no information when both sides have the same gender.
* **Results:** across the candidate settings in `results/config_validation.csv` (temperature $\tau$, learning rate, same-gender loss weight, hard-batch share, dataset weights, demographic weights), the submitted setting has 11.12% mean validation EER (seed std 0.17%), and no variant beats it by more than the seed noise (Table IV in the paper). Removing the South Asian groups (+0.38%), the hard same-gender batches (+0.31%) or the gender term on no_gender lists (+0.13%) makes the validation EER worse on all 3 seeds (Table V in the paper).
* **Re-running:** `scripts/03_model_selection.sh` runs the sweep from scratch into `$FVM_DATA/work/sweep/runs.csv` without using or pre-copying prior result files into the work folder. An optional `--clean` flag (`bash scripts/03_model_selection.sh --clean`) clears any existing run cache first.
* **Output:** Generates `results/config_validation.csv` (summary of 29 candidate settings and ablations), `results/config_validation_runs.csv` (63 runs across seeds 0, 1, 2), and the LaTeX tables `results/config_table.tex` (Tables IV and V in the paper).

---

### Step 4: Final Model Training (`scripts/04_train.sh`)

Trains the two linear towers (face 4,864 $\rightarrow$ 256, voice 5,056 $\rightarrow$ 256) on **all training identities**
using the frozen configuration (`configs/system.yaml`):
* **Loss:** Multi-positive supervised contrastive loss ($\tau = 0.05$) + same-gender hard negatives.
* **Batches:** 512 identities per batch (including 35% hard same-gender batches).
* **Optimization:** AdamW ($10^{-3}$, weight decay $10^{-4}$), 200 warm-up steps, cosine schedule over 4,000 steps, 1,000 updates.
* **Output:** Saves the trained model to `checkpoints/model.pt` (verified with `SHA256SUMS`).

---

### Step 5: Validation Check (`scripts/05_validate.sh`)

Retrains the model with the 502 validation identities left out and computes the validation report across
all speech conditions and tracks (`results/validation_report.csv`):
* **Validation lists:** Evaluates all 240 lists across the 6 dataset conditions. Running `scripts/05_validate.sh` (seed 0) produces `results/validation_report.csv` with 11.32% mean EER (no_gender 8.97%, gender 13.68%), consistent with the 3-seed sweep average of 11.12% (seed standard deviation $\sigma = 0.17\%$).

---

## Step 6: Inference & Trial Scoring (`scripts/06_submit.sh`)

Inference is standalone. It requires only Python, one GPU, and `checkpoints/model.pt`.
It does **not** need any training data, training features, or retraining.

### Input Format
A folder with trial list text files matching the challenge structure:
```
ROOT/no_gender/English_valid.txt   ROOT/no_gender/Bangla_valid.txt
ROOT/gender/English_valid.txt      ROOT/gender/Bangla_valid.txt
```
Each line contains: `<pair_id> <voice_path> <face_path>` (relative to the list directory).
The challenge evaluation folder (`evaluation_phase/`) is supported as-is.

### Running inference

```bash
scripts/06_submit.sh eval /path/to/evaluation_phase submission/eval_submission.zip
```

This runs three steps:
1. `python -m fvmatch.submit register eval ROOT`: Registers lists and counts trials.
2. `python -m fvmatch.submit extract eval`: Extracts frozen embeddings for listed media files (skipped if pre-extracted evaluation features are detected under `$FVM_DATA/features/lists_eval`).
3. `python -m fvmatch.submit score eval --out out.zip`: Computes pairwise cosine similarity + demographic terms,
   negating the score (as lower score = higher match probability for CodaBench). Scoring pre-extracted evaluation features finishes in ~5 seconds and reproduces `submission/eval_submission.zip` identically.

### Submission Output
A CodaBench-ready ZIP archive holding:
```
no_gender/sub_score_v4_English_heard.txt
no_gender/sub_score_v4_Bangla_unheard.txt
gender/sub_score_v4_English_heard.txt
gender/sub_score_v4_Bangla_unheard.txt
```

---

## Reproducibility & Determinism

* All random seeds are fixed. With identical extracted features, software dependencies, and GPU hardware,
  retraining reproduces the submitted checkpoint (`checkpoints/model.pt`) deterministically (and within standard GPU floating-point variance across architectures).
* An identity classification head was instantiated during exploratory prototyping but was never part of the model or loss; `train.py` retains a dummy RNG draw matching its initialization so the PyTorch CPU RNG sequence (and subsequent batch sampling) reproduces `checkpoints/model.pt` deterministically.
* Scoring pre-extracted evaluation features reproduces the submission ZIP identically. Fresh end-to-end extraction
  from media files yields scores within ~5e-4 due to standard non-deterministic GPU kernel floating-point reductions.

---

## Compliance Declarations

- **Pretrained encoders:** 14 frozen model checkpoints with 16 outputs: 6 face and 8 voice embeddings for the towers, plus 2 age/gender predictors used at scoring time. Only the two linear projection towers are trained.
- **Bengali filtering:** External audio clips whose top-1 VoxLingua107 label is Bengali are removed before training (1,321 dropped, 605,886 kept; see Step 1). All pretrained audio models are used frozen, without any adaptation. Their upstream pretraining data may include some Bengali speech from web sources.
- **Trial-independent scoring:** Every trial is scored from its own face and voice files in a single forward pass.
  The only test-time augmentation is horizontal-flip feature averaging in the ArcFace extractor, applied in the same way to training and test images. No cohort normalization, score calibration, or transductive or graph-based methods are used.
- **No tuning on progress or evaluation data:** Progress-phase scores were seen on CodaBench during development, but no model parameter, architecture choice, hyperparameter, threshold or demographic weight was chosen or tuned with them. All settings were chosen on the held-out validation split only, also during the evaluation phase.
- **Data redistribution:** Raw media from the source datasets is not redistributed. For verification, a pre-extracted feature bundle (embeddings only, 12.07 GB compressed) is shared privately with the challenge organizers, so they can run Steps 3 to 6 without downloading the raw videos or re-extracting features.
