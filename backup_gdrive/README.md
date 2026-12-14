# FLAG 2027 backup (made 2026-12-14)

Offline backup of the FLAG 2027 face-voice association project (system MELP, 13.82% mean EER, 1st place).
It holds only what is **not** in the GitHub repos or the pre-extracted feature bundle.

The code, trained models and result logs are in the GitHub repo (`FLAG-SP-GC`, folders `MELP/` and
`final_sub/`). The features of the final system are in the pre-extracted feature bundle (~12 GB, Google Drive).

Check the files after downloading: `sha256sum -c SHA256SUMS` (Linux/macOS) or
`Get-FileHash -Algorithm SHA256 *.zip` (Windows) and compare with `SHA256SUMS`.

---

## 1. `FLAG_core_backup.zip` (3.3 GB)

| Path in zip | Size | What it is |
|---|---:|---|
| `challenge/train_set.zip` | 1.4 GB | Official FLAG 2027 training set as distributed (70 English identities, faces + voices) |
| `challenge/dev_set.zip` | 1.0 GB | Official dev set (4 trial lists, faces + voices) |
| `challenge/evaluation_phase.zip` | 0.5 GB | Official evaluation set (4 trial lists, 2,326 trials) |
| `challenge/eval_lists_corrected/` | small | Our copy of the 4 eval lists with the organizers' face-path typo in `gender/English_valid.txt` fixed |
| `models/wespeaker_vb2/` | 0.4 GB | WeSpeaker VoxBlink2 SimAM-ResNet-100 ONNX models (`_ft` is the one the system uses). The only encoder that is not downloaded automatically |
| `claude_memory_notes/` | small | Project notes and decisions kept by the coding assistant (history, not needed to run anything) |

The challenge data is the organizers' material: do not redistribute it.
For training, unpack the train set so that `$FVM_DATA/raw/challenge/train_set/train_set/train_English.txt` exists,
and put the gender file `meta_file_train_set.csv` in `$FVM_DATA/raw/challenge/`.
The ONNX model goes to `$FVM_DATA/models/wespeaker_vb2/`.

## 2. `voxblink2_clips.zip` (12.8 GB)

Our downloaded VoxBlink2 training clips (non-English, Bengali excluded): 53,395 voice clips (`.wav`) with one
face crop each (`.jpg`), 19,952 speaker folders in 80 language folders, plus `index.parquet` / `index.jsonl`.
Layout: `voxblink2/<language>/<speaker_id>/<video>_<segment>.{wav,jpg}`.

Needed only to extract features from raw media again. Source YouTube videos can disappear over time, so
these clips may not all be downloadable again. Place under `$FVM_DATA/raw/youtube/voxblink2/`.

## 3. `voxblink2_annotations.zip` (12.6 GB)

Official VoxBlink2 metadata (https://voxblink2.github.io/), needed by the VoxBlink2 download step:

| File | Size | What it is |
|---|---:|---|
| `vb2_meta.tar.gz` | 10.6 GB | Segment annotations (video ids, timestamps) |
| `asr_res.tar.gz` | 1.7 GB | Speech recognition results with language tags |
| `spk_info.tar.gz` | 175 MB | Speaker information |
| `vb2_lang.parquet` | 57 MB | Our per-segment language table built from the above |
| `vb2_candidates.parquet` | 8 MB | Our candidate segment list for the download |
| `spk2videos` | 26 MB | Speaker to video map |
| `listing.json` | small | File listing of the download |

Place under `$FVM_DATA/raw/youtube/_meta/`.

---

## Not in this backup (on purpose)

- VoxCeleb1/2 and MAV-Celeb raw media: public, downloaded again by `scripts/01_download.sh`.
- Pretrained encoders other than the WeSpeaker VoxBlink2 model: downloaded automatically at pinned versions.
- Old experiment runs, candidate systems and submission zips: results are logged in the repo notes.
