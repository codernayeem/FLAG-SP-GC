# Face-voice association system for FLAG 2027

A face-voice association system for the FLAG 2027 challenge. A face and a voice are each represented by frozen
pretrained encoders. Two linear towers map them into one 256-d space, and the score of a trial is the cosine of the
two embeddings plus two fixed attribute-agreement terms (gender, age). All four lists use the same trained model.

The system description is in `paper/system_description.tex`.

## Layout

```
configs/system.yaml        encoders, model, training and scoring settings of the submitted system
checkpoints/model.pt       trained towers + configuration + scoring statistics (SHA256SUMS)
resources/                 the VoxBlink2 training segments and the two South Asian identity groups
fvmatch/download/          downloads: public archives, YouTube segments (VoxBlink2, VoxCeleb1 test), identity groups
fvmatch/extract/           frozen encoders and the extraction pipeline (one feature cache per source and encoder)
fvmatch/data.py            training rows, identity table, embedding banks
fvmatch/model.py           the two towers
fvmatch/train.py           training
fvmatch/split.py           validation identities (held out from the training data) and validation lists
fvmatch/validate.py        validation run and report
fvmatch/score.py           trial scoring
fvmatch/system.py          checkpoint I/O, scoring of a list
fvmatch/submit.py          list registration, extraction and the submission zip
scripts/                   the whole pipeline as shell steps
results/validation_report.csv   validation EER per group (fvmatch.validate)
submission/dev_submission.zip   the development lists scored by this system (fvmatch.submit)
submission/eval_submission.zip  the evaluation lists scored by this system (fvmatch.submit)
paper/                     system description (LaTeX source and PDF)
```

## Setup

Python 3.12, one CUDA GPU (12 GB is enough), about 25 GB of RAM for training.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install "git+https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188" --no-deps
export FVM_DATA=/path/to/data     # all downloads, features and outputs go below this folder
```

The VoxBlink2 SimAM-ResNet100 model (`voxblink2_samresnet100_ft.onnx`, WeSpeaker pretrained models) goes to
`$FVM_DATA/models/wespeaker_vb2/`. Its sha256 is checked on load. All other pretrained weights are fetched from
the Hugging Face Hub, GitHub releases or pip, pinned to a revision.

## Pipeline

| step | command | notes |
|---|---|---|
| 1 data | `scripts/01_download.sh` | Public archives, VoxCeleb1 test faces and the listed VoxBlink2 segments. The FLAG challenge data is placed by hand under `$FVM_DATA/raw/challenge/`. |
| 2 features | `scripts/02_extract.sh` | Every training source, every encoder, on the GPU; resumable. Bengali speech is dropped from external data by language ID. |
| 3 train | `python -m fvmatch.train --out checkpoints/model.pt` | Builds the embedding banks and trains the two towers. |
| 4 validate | `python -m fvmatch.validate` | Retrains with the validation identities left out, then scores the validation lists. |
| 5 submit | `scripts/05_submit.sh NAME LIST_ROOT out.zip` | Registers a list folder, embeds its files, scores every trial and writes the zip. |

Steps 3 to 5 need only the extracted features. Step 5 needs only `checkpoints/model.pt` and the features of the
listed files.

## Determinism

Seeds are fixed. With the same features, GPU and software stack, retraining gives the same checkpoint. Features
extracted from re-downloaded media can differ slightly (for example, videos that are no longer online).

## Rules

- Every encoder and attribute model is a publicly available pretrained model, used frozen. Only the two linear
  towers are trained.
- No Bengali speech is used. External speech whose VoxLingua107 top-1 language is Bengali is dropped together
  with its face. Bengali VoxBlink2 speakers are never fetched, and MAV-Celeb Bengali folders are skipped. The FLAG
  training data is English only.
- Every trial is scored on its own from its face file and its voice file. There is no cohort, list or score
  normalisation, and no statistic of any test list is used. The only per-list setting is the track
  (gender / no_gender), which picks the weights of the two attribute terms. Nothing depends on the list language.
- No identity lookup of any kind. The South Asian identity groups come from language labels only.
- Raw media and features are not redistributed. Each dataset is used under its own terms.
