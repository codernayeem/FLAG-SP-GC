# MELT: Multi-Encoder Linear Towers for face-voice association across languages and gender

Code and trained model of **MELT**, our system for the Face-voice Association across LAnguages and Gender
(FLAG) 2027 challenge (ICASSP 2027 Grand Challenge). MELT ranked first with a mean equal error rate (EER) of
**13.82%** on the official evaluation set (FOP baseline: 35.32%).

Given one face image and one voice clip, MELT outputs a score for whether they belong to the same person. The
test data has unseen speakers, an unheard language (Bengali), and gender-constrained trials in which every
negative pair has two people of the same gender.

## Method in short

* **Frozen encoders.** 12 public pretrained encoders, never fine-tuned: 6 face blocks (FaceNet, ArcFace R100,
  FaRL B/16, OpenCLIP H/14, PE-Core L/14, MetaCLIP 2 bigG/14) and 8 voice blocks (WeSpeaker ResNet-293 and
  ResNet-34, VoxBlink2 SimAM-ResNet-100, ECAPA-TDNN, layers 6/12/18 of an age-gender wav2vec2, layer 6 of an
  emotion wav2vec2). Each block is L2-normalized, centered, re-normalized and scaled by 1/sqrt(k), giving
  4,864-d face and 5,056-d voice inputs.
* **Linear towers.** One tower per modality: input dropout (p = 0.7), a linear map to 256 dimensions and
  L2-normalization. These two towers (2.5 M parameters) are the only trained part.
* **Same-gender contrastive training.** A multi-positive supervised contrastive loss (tau = 0.05) over all batch
  voices, plus the same loss over same-gender voices only. 35% of batches are hard batches: one anchor identity
  and its 63 nearest same-gender identities, 8 pairs each.
* **Training data.** FLAG train plus public MAV-Celeb v1-v3, VoxCeleb1/2 and a VoxBlink2 subset (15,433
  identities); clips that a language identifier labels as Bengali are removed, so Bengali stays unheard.
  Speakers of 12 South Asian languages form two dedicated sampling groups.
* **Scoring.** Cosine similarity of the two 256-d embeddings. On standard (not gender-constrained) lists, two
  fixed attribute terms are added: predicted gender agreement (weight 0.06) and predicted age difference
  (weight 0.01). Every trial is scored on its own.

## Results

Official evaluation EER (%):

| System | Standard English | Standard Bengali | Gender-constr. English | Gender-constr. Bengali | Mean |
|---|---:|---:|---:|---:|---:|
| FOP baseline | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |
| **MELT** | **10.20** | **11.47** | **14.90** | **18.72** | **13.82** |

Validation on 502 held-out training identities (240 challenge-style lists): 11.12% mean EER over three seeds
(std 0.17). `scripts/04_validate.sh` (seed 0) gives 11.32% (standard 8.97%, gender-constrained 13.68%);
the per-dataset table is in `results/validation_report.csv`.

## Repository layout

```
configs/system.yaml          encoders, model, training schedule and scoring weights
checkpoints/model.pt         trained towers + configuration + scoring statistics (checksum in SHA256SUMS)
resources/                   VoxBlink2 segment list and the two South Asian identity lists
fvmatch/download/            download of the public datasets (archives, YouTube segments, identity lists)
fvmatch/extract/             feature extraction with the frozen encoders and attribute predictors
fvmatch/data.py              training rows, identity tables and embedding banks
fvmatch/model.py             the two linear towers
fvmatch/train.py             training loop and contrastive loss
fvmatch/split.py             held-out validation identities and challenge-style validation lists
fvmatch/validate.py          validation (EER per list)
fvmatch/score.py             trial score: cosine + attribute terms
fvmatch/system.py            checkpoint loading and list scoring
fvmatch/submit.py            list registration, feature extraction and score files in the challenge format
scripts/01-05                the pipeline, one script per step
results/validation_report.csv   validation EER per dataset, language condition and track
tests/                       unit tests that need no data
```

## Setup

* Python 3.12, one CUDA GPU (12 GB VRAM is enough), about 25 GB RAM for training.

```bash
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0
pip install -r requirements.txt
pip install "git+https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188" --no-deps
export FVM_DATA=/path/to/data     # downloads, features and outputs go below this folder
pytest tests                      # quick checks, no data needed
```

The VoxBlink2 SimAM-ResNet-100 ONNX checkpoint (`voxblink2_samresnet100_ft.onnx`, from the WeSpeaker
pretrained models) goes to `$FVM_DATA/models/wespeaker_vb2/`; its SHA256 is checked on load. All other
pretrained weights are downloaded on first use from the Hugging Face Hub, GitHub releases or PyPI, at pinned
revisions.

## Quick start: score trial lists with the trained model

Only `checkpoints/model.pt` is needed; no training data.

A list folder follows the challenge layout:

```
ROOT/no_gender/English_*.txt   ROOT/no_gender/Bangla_*.txt
ROOT/gender/English_*.txt      ROOT/gender/Bangla_*.txt
```

Each line is `<pair_id> <voice_path> <face_path>`, with paths relative to the list file. Then:

```bash
bash scripts/05_score.sh NAME /path/to/ROOT scores.zip
```

This embeds every listed file with the frozen encoders, scores every pair and writes a zip with
`<track>/sub_score_v4_English_heard.txt` and `<track>/sub_score_v4_Bangla_unheard.txt`, one line
`<pair_id> <score>` per pair in list order. The challenge scorer treats a **lower** score as a more likely
match, so the files hold the negated similarity.

## Full pipeline

| Step | Script | What it does | Time (RTX 4070) |
|---|---|---|---|
| 1 | `scripts/01_download.sh` | Downloads MAV-Celeb, VoxCeleb1/2 and the VoxBlink2 segments | several hours |
| 2 | `scripts/02_extract.sh` | Extracts features with all frozen encoders, removes Bengali clips, rebuilds the South Asian identity lists | about 12 h |
| 3 | `scripts/03_train.sh [out.pt]` | Trains the two towers on all training identities | about 15 min |
| 4 | `scripts/04_validate.sh` | Retrains without the 502 validation identities and scores the 240 validation lists | about 5 min |
| 5 | `scripts/05_score.sh NAME ROOT out.zip [ckpt]` | Scores a folder of trial lists | a few minutes |

### 1. Data

The FLAG 2027 training data is distributed by the challenge organizers; place it under
`$FVM_DATA/raw/challenge/` (`train_set/` and `meta_file_train_set.csv`). VoxBlink2 annotations
(`vb2_meta.tar.gz`, `asr_res.tar.gz`, https://voxblink2.github.io/) go to `$FVM_DATA/raw/youtube/_meta/`.
Everything else is downloaded by `scripts/01_download.sh`.

| Source | Identities | Faces | English voices | Other voices |
|---|---:|---:|---:|---:|
| FLAG train | 70 | 6,041 | 4,029 | 0 |
| MAV-Celeb v1-v3 | 198 | 128,964 | 19,667 | 21,396 |
| VoxCeleb1/2 test | 158 | 39,853 | 36,950 | 2,901 |
| VoxCeleb2 dev (all non-English, 10% of English) | 5,988 | 492,650 | 66,529 | 426,117 |
| VoxBlink2 subset (non-English) | 9,019 | 32,569 | 0 | 32,326 |
| **Total** | **15,433** | **700,077** | **127,175** | **482,740** |

**Bengali filtering.** The VoxLingua107 language identifier (`speechbrain/lang-id-voxlingua107-ecapa`) runs on
every external clip; the 1,321 clips with Bengali as top-1 label are removed (listed in `dropped.parquet` in
each feature folder). For VoxCeleb2, the paired face is removed too.

**South Asian groups.** Identities whose speech is in one of 12 South Asian languages (Hindi, Urdu, Tamil,
Telugu, Malayalam, Marathi, Gujarati, Punjabi, Nepali, Sinhala, Kannada, Sindhi) form two sampling groups:
454 VoxCeleb2 dev and 6,190 VoxBlink2 identities (`resources/idsets/`). Step 2 rebuilds both lists from the
language labels and compares them with the shipped ones.

### 2. Features

Features are stored as `$FVM_DATA/features/<source>/<encoder>/{index.parquet, emb.npy, meta.json}`.

| Modality | Encoder | Id | Dim | Checkpoint |
|---|---|---|---:|---|
| Face | FaceNet | `facenet` | 512 | `facenet-pytorch==2.6.0` (VGGFace2) |
| | ArcFace ResNet-100 | `arcface_r100` | 512 | InsightFace `antelopev2` (`glintr100.onnx`); aligned 112x112, flip-averaged |
| | FaRL ViT-B/16 | `farl_b16` | 512 | FaRL GitHub release |
| | OpenCLIP ViT-H/14 | `clip_vith14` | 1024 | HF `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| | PE-Core ViT-L/14 | `pe_core_l14` | 1024 | timm `vit_pe_core_large_patch14_336.fb` |
| | MetaCLIP 2 bigG/14 | `metaclip2_g14` | 1280 | timm `vit_gigantic_patch14_clip_224.metaclip2_worldwide` |
| Voice | WeSpeaker ResNet-293 | `wespeaker_r293` | 256 | HF `Wespeaker/wespeaker-voxceleb-resnet293-LM` |
| | WeSpeaker ResNet-34 | `wespeaker_r34` | 256 | HF `Wespeaker/wespeaker-voxceleb-resnet34-LM` |
| | SimAM-ResNet-100 (VoxBlink2) | `vb2_samr100ft` | 256 | WeSpeaker `voxblink2_samresnet100_ft.onnx` |
| | ECAPA-TDNN | `ecapa_sb` | 192 | HF `speechbrain/spkrec-ecapa-voxceleb` |
| | wav2vec2 age-gender, layers 6/12/18 | `aud24_l6/l12/l18` | 1024 each | HF `audeering/wav2vec2-large-robust-24-ft-age-gender` |
| | wav2vec2 emotion, layer 6 | `audemo_l6` | 1024 | HF `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` |
| Attributes | MiVOLO v2 (face age, gender) | `mivolo_v2` | 2 | HF `iitolstykh/mivolo_v2` |
| | wav2vec2 age-gender (voice age, gender) | `audeering_age_gender` | 3 | HF `audeering/wav2vec2-large-robust-6-ft-age-gender` |

Preprocessing: SCRFD face detection (InsightFace `buffalo_l`), Silero VAD (`silero-vad==6.2.3`). Speaker
encoders embed voiced speech of up to 6 s whole and average 3 s windows (1.5 s hop) for longer speech;
wav2vec2 features are averaged over time.

### 3. Training

`scripts/03_train.sh` trains with the settings in `configs/system.yaml`: batches of 512 identities, AdamW
(learning rate 1e-3, weight decay 1e-4), 200 warm-up steps and a cosine schedule with a 4,000-step horizon,
stopped after 1,000 updates (about 15 min on one RTX 4070). Seeds are fixed; with the same features, software
and GPU, training reproduces `checkpoints/model.pt`. `train.py` keeps one unused random draw so that the
random sequence matches the released checkpoint.

### 4. Validation

`scripts/04_validate.sh` holds out 502 gender-stratified training identities, retrains on the rest and scores
240 challenge-style lists (200 trials each) covering both tracks, heard and unheard languages, and four data
sources (FLAG train, MAV-Celeb, VoxCeleb2 dev, VoxBlink2). Bengali is never used. EER is computed per list and
averaged; the result is written to `$FVM_DATA/work/validation/report.csv` (see `results/validation_report.csv`).

## Data and licenses

Raw media and extracted features of the source datasets are not redistributed; use the download scripts and
follow each dataset's terms. Pretrained encoders keep their own licenses.

## Citation

```bibtex
@inproceedings{nayeem2027melt,
  author    = {Nayeem, Md. and Shujon, Md. Shakhoyat Rahman and Mahim, Sheikh Md. Galib},
  title     = {{MELT}: Multi-encoder linear towers for face-voice association across languages and gender},
  booktitle = {Proc. ICASSP},
  year      = {2027}
}
```
