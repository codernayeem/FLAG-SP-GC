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
results/config_validation.csv   validation EER when one setting is changed, 3 seeds (fvmatch.sweep --summary)
results/config_validation_runs.csv  every run of that study (fvmatch.sweep)
submission/eval_submission.zip  the evaluation lists scored by this system (fvmatch.submit)
paper/                     system description (LaTeX source and PDF; config_table.tex is written by fvmatch.sweep)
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
| 3 model selection | `scripts/03_model_selection.sh` | Hyperparameter validation sweep: evaluates candidate settings and component ablations on the held-out validation set across seeds 0, 1, 2 to select the optimal configuration (`results/config_validation*.csv`, `paper/config_table.tex`). About 2 hours on one GPU. |
| 4 train | `scripts/04_train.sh [out.pt]` | Trains the selected model on all training identities using the chosen configuration and writes the checkpoint (`checkpoints/model.pt`). |
| 5 validate | `scripts/05_validate.sh` | Validation check on held-out training identities (retrains without them, then scores the validation lists). |
| 6 submit | `scripts/06_submit.sh NAME LIST_ROOT out.zip` | Inference: registers a list folder, embeds its files, scores every trial and writes the zip (see Inference below). |

Steps 3 to 5 need only the extracted features. Step 6 needs only `checkpoints/model.pt` and the features of the
listed files.

## Inference: scoring trial lists with the shipped checkpoint

Inference needs the setup above, one GPU and `checkpoints/model.pt`. It does not need any training data,
training features or retraining. The pretrained encoders are downloaded on first use; only the VoxBlink2 ONNX file
is placed by hand (see Setup).

**Input.** A folder with one list per track and language, as in the challenge download:

```
ROOT/no_gender/English_valid.txt   ROOT/no_gender/Bangla_valid.txt
ROOT/gender/English_valid.txt      ROOT/gender/Bangla_valid.txt
```

Each line is `<pair_id> <voice> <face>`, with paths relative to the list's folder. The track is the folder name and
the language is the part of the file name before `_`. The challenge evaluation folder (`evaluation_phase/`) can be
used as it is. Its `gender/English_valid.txt` writes each face path with a space for the last slash; the reader
handles this.

**Run.**

```bash
scripts/06_submit.sh eval /path/to/evaluation_phase submission/eval_submission.zip
```

This runs three commands, which can also be run one by one:

| command | what it does |
|---|---|
| `python -m fvmatch.submit register eval ROOT` | Records the list folder under the name `eval` and prints the number of pairs per list. |
| `python -m fvmatch.submit extract eval` | Embeds every listed face and voice with the frozen encoders and attribute models (GPU). Each file is embedded on its own; a file listed several times is embedded once (by content). Features go to `$FVM_DATA/features/lists_eval/`. Resumable. |
| `python -m fvmatch.submit score eval --out out.zip [--ckpt checkpoints/model.pt]` | Scores every pair on its own with the fixed model and weights and writes the zip. |

**Output.** A zip with `no_gender/` and `gender/`, each holding `sub_score_v4_English_heard.txt` and
`sub_score_v4_Bangla_unheard.txt`. Each file has one line `<pair_id> <score>` per pair, in list order. The score is
the negated similarity: lower means more likely the same person, which is how the challenge scorer reads it.

**Check.** `python -m fvmatch.system stats --ckpt checkpoints/model.pt` prints the stored configuration.
`submission/eval_submission.zip` is the output of these steps on the evaluation lists. Scoring the stored features
again gives identical scores. Features extracted again from the media gave scores within about 5e-4 in our
check, because GPU kernels are not bit-exact.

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
- No model parameters, hyperparameters, or scoring weights were selected or modified using progress or evaluation
  scores or evaluation-set information; all choices were decided on the held-out training validation set prior to evaluation.
- No identity lookup of any kind. The South Asian identity groups come from language labels only.
- Raw media and features are not redistributed. Each dataset is used under its own terms.
