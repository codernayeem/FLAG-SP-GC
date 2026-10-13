# tailor_v0: every embedding model on every split (local RTX 4070)

Face and voice embeddings from every encoder used anywhere in this repo (SKT and nym), extracted with
one fixed recipe per encoder and applied identically to every split. The runs happen on a local
machine (RTX 4070 12 GB, 32 cores, WSL2); nothing uses Kaggle.

Raw media and features live in the gitignored `tailor_data/` and are never committed or uploaded.

## What is extracted

| Source | What | Items |
|---|---|---|
| `challenge` | train + dev faces and voices (unique by sha1; dev copies of a file share one row) | 10,485 faces, 7,541 voices |
| `train_shift` | train voices degraded with `flag.features.voice.degrade` (SKT shift set: telephone / codec / noise / reverb) | 4,029 voices |
| `nym_aug_faces` | nym_v0 augmented train faces (flip / blur / bright), the exact files nym used | 19,455 files |
| `nym_aug_voices` | nym_v0 augmented train voices (speed 0.9 / 1.1, noise 20 dB) | 19,455 files |
| `mavv1`, `mavv3` | MAV-Celeb v1 / v3 train splits, every face frame and voice segment | v1 278,610 / 18,043; v3 41,650 / 3,017 |
| `vox2test` | VoxCeleb2 test, every utterance (face = middle frame, voice = audio track) | 36,237 |
| `vox2dev_1..6` | VoxCeleb2 dev, every utterance, one source per joined zip `vox2_mp4_<k>.zip` | about 1.09M |

External sources (MAV-Celeb, VoxCeleb2) run VoxLingua107 language ID on every voice; an item whose
top-1 language is Bengali is dropped, face and voice (`dropped.parquet`). This model also labels some
South Asian-accented English as Bengali (16 of 64 FLAG English train clips in the smoke test), so the
rule is conservative: it drops some English clips too. P(Bengali) is kept for every kept voice.

## Encoders and recipes

| Encoder | Dim | Recipe |
|---|---:|---|
| `vggface_fc7` | 4096 | organiser recipe: PIL RGB resize 224, BGR minus VGG-Face means, fc7 after ReLU. Parity with the organiser features: cosine >= 0.9999995 |
| `facenet` | 512 | nym recipe: PIL resize (160, 160) bilinear, (x-0.5)/0.5, InceptionResnetV1 `vggface2`, L2. Parity with nym's files: cosine >= 0.999998 |
| `arcface_r50` | 512 | SCRFD det_10g on a 2x upscale of the 56 px padded image, 5-point `norm_crop` 112, insightface buffalo_l w600k_r50, flip TTA (SKT recipe) |
| `arcface_r100` | 512 | same crop, antelopev2 glintr100 |
| `adaface_ir101` | 512 | same crop, CVLFace AdaFace IR-101 WebFace12M |
| `adaface_ir50` | 512 | same crop, CVLFace AdaFace IR-50 WebFace4M (author's checkpoint) |
| `face_attr` | 2 | insightface genderage on the detected box: (p_male, age) |
| `face_quality` | 4 | det_score, box_size, blur_lapvar, yaw_proxy |
| `wespeaker_r293` | 256 | canonical segments (below); the pinned ONNX graph converted to torch, fp16 (cosine vs ONNX fp32 >= 0.99999) |
| `wespeaker_r34` | 256 | same |
| `ecapa_sb` | 192 | canonical segments; speechbrain spkrec-ecapa-voxceleb |
| `ecapa_sb_pool` | 6144 | same model, pooled statistics (asp_bn output); no per-window file |
| `wavlm_sv` | 512 | canonical segments; microsoft/wavlm-base-plus-sv, fp16 (cosine vs fp32 >= 0.999998) |
| `ecapa_org` | 192 | organiser recipe: whole clip, no VAD, padded batches with relative lengths, **not L2-normalised** (norms about 80 to 220, as in the organiser features; normalise before use). Parity with the organiser features: cosine min 0.998, median 0.99994 |

Canonical voice segments: 16 kHz mono, Silero VAD (full clip if under 1 s of speech remains). Clips
of 6 s or less are embedded whole, centre-trimmed to a multiple of 0.1 s (at most 0.1 s removed, so
that clips batch without padding). Longer clips use 3 s windows with a 1.5 s hop. The clip
embedding is L2(mean of the L2-normalised segment embeddings), and the per-segment embeddings are
kept in `windows.npy`.

Face and voice models never share a process. Together they overfill the 12 GB card, and WSL then
pages GPU memory into system RAM and slows every call 3 to 5 times. Each source runs a voice pass
(language ID first for external data) and a face pass concurrently, then a finalize step.

## Data notes

- MAV-Celeb v1 / v2 repeat the same face image across consecutive frames of a video (up to about
  1,000 byte-identical files). Caches hold one row per unique content (sha1): v1 has 278,610 face
  files but 49,720 unique faces, v2 has 371,626 files but 37,603 unique. `items_face.parquet` maps
  every file to its sha1, so per-file lookups still work. No duplicate crosses identities in v1/v2;
  MAV-Celeb v3 has one image filed under two identities.
- VoxCeleb2 mp4s with a missing audio or video stream (about 0.1%) are recorded in `errors.parquet`.
- VoxCeleb2 dev keeps every non-English clip and a deterministic 10% of the English ones (language
  = VoxLingua107 top-1; 'cy' counts as English since 2026-10-05, because VoxLingua107 labels much
  accented English as Welsh); dropped clips are listed in `dropped.parquet` with reason
  `english_sampled`. After this change VoxCeleb2 dev keeps 492,646 clips (the Results table below
  predates it: per-zip voices 95,311 / 91,072 / 85,070 / 94,254 / 94,671 / 32,268).
- VoxBlink2 stopped at 482 clips after YouTube required a sign-in (user decision 2026-10-01).

## Layout

```
tailor_data/
  raw/<group>/...                       downloads (+ .ok markers with size / sha256 / zip entry count)
  features/<source>/<encoder>/          flag.features.cache layout:
      index.parquet                     sha1, path (zip member or file), emb_row, identity, split, lists, ...
      emb.npy                           float16 (n, d)
      meta.json                         checkpoint, recipe, source, git sha, date
      windows.npy, windows.parquet      per-segment embeddings (windowed voice encoders)
  features/<source>/items_face.parquet, items_voice.parquet, dropped.parquet, errors.parquet,
      manifest.parquet, extract_report.json (counts, sanity EERs, hours)
  logs/, reports/
```

Loading:

```python
from pathlib import Path
from flag.features import cache
index, emb, meta = cache.read("wespeaker_r293", Path("tailor_data/features/vox2dev_1"))
```

## How to run

```bash
python -m tailor.download                  # resumable, in priority order
python -m tailor.run_all --workers 10      # every source; waits for its downloads; resumable
python -m tailor.extract <source> --pass voice|face|finalize [--limit N]   # one source / pilot
python -m tailor.verify parity|coverage|sanity <source>
```

Environment: `requirements-tailor.txt` (Python 3.12 venv made with uv). insightface 0.7.3 is built
from source. On a machine without a C compiler, use `ziglang` as CC/CXX through small wrapper
scripts that drop `-Wl,--exclude-libs` (unsupported by zig's linker).

## Differences from the SKT and nym extractions

- SKT embedded clips of 6 s or less at their exact length. tailor trims them by at most 0.1 s so they
  batch. Every split is re-extracted with the tailor recipe, so nothing is mixed.
- nym's ArcFace / AdaFace used unaligned 112 px resizes of the loose crop and third-party ONNX copies.
  Their cosine to the aligned embeddings is about 0, so they are not reused.
- nym's ECAPA / WavLM `full` embed the whole clip without VAD (cosine to tailor 0.89 to 0.99). nym's
  `seg_std` files are zero for the 60-65% of clips shorter than two 6 s slices. `windows.npy` gives
  mean and std over 3 s segments instead.

## Results (2026-10-02)

All 16 sources are complete (`extract_report.json` has `complete: true`). Counts are unique file contents (sha1). voxblink2 is as of 2026-10-02 07:56 UTC: the YouTube fetch is still running and re-extracts that source, so its row will grow. Per-(source, encoder) detail is in `tailor_data/reports/catalog.parquet` and `catalog.md`.

| Source | Unique faces | Unique voices | Identities | Dropped Bengali | Dropped English-sampled | Errors | GPU hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| `challenge` | 10,485 | 7,541 | 71 | 0 | 0 | 0 | 0.12 |
| `train_shift` | 0 | 4,029 | 70 | 0 | 0 | 0 | 0.04 |
| `nym_aug_faces` | 18,123 | 0 | 70 | 0 | 0 | 0 | 0.11 |
| `nym_aug_voices` | 0 | 14,543 | 70 | 0 | 0 | 0 | 0.01 |
| `mavv1` | 49,720 | 17,485 | 64 | 18 | 0 | 0 | 1.62 |
| `mavv2` | 37,603 | 20,562 | 84 | 75 | 0 | 0 | 5.16 |
| `mavv3` | 41,641 | 3,016 | 50 | 0 | 0 | 0 | 0.25 |
| `vox2test` | 36,233 | 36,233 | 118 | 4 | 0 | 0 | 0.44 |
| `vox1test` | 3,620 | 3,618 | 40 | 0 | 0 | 0 | 0.05 |
| `voxblink2` | 488 | 487 | 79 | 1 | 0 | 0 | 0.00 |
| `vox2dev_1` | 117,238 | 117,237 | 1117 | 88 | 21,199 | 274 | 2.93 |
| `vox2dev_2` | 113,565 | 113,565 | 1117 | 103 | 91,019 | 128 | 4.74 |
| `vox2dev_3` | 106,267 | 106,266 | 1098 | 158 | 95,231 | 150 | 4.56 |
| `vox2dev_4` | 115,541 | 115,540 | 1156 | 291 | 89,306 | 150 | 4.84 |
| `vox2dev_5` | 116,910 | 116,909 | 1152 | 292 | 88,547 | 298 | 5.68 |
| `vox2dev_6` | 38,893 | 38,893 | 358 | 16 | 28,813 | 140 | 0.58 |
| **Total** | **806,327** | **715,924** | 6,714 | 1046 | 414,115 | 1140 | **31.13** |

Identities are summed per source; the same person may appear in several sources. `challenge` counts 70 train ids plus the empty label of the dev rows (dev has no identity labels), so its 71 is really 70. Faces and voices in the nym augmentation sources and `train_shift` are derived files, so their unique counts are below the file counts (nym faces 19,455 files, voices 19,455 files). Dropped Bengali = VoxLingua107 top-1 language Bengali (face and voice dropped together); the English-sampled rows are VoxCeleb2 dev English clips outside the 10% sample. Errors are mp4s with a missing audio or video stream.

Each source holds 6 face encoders, 5 voice encoders, 2 face-attribute and 4 voice-attribute caches (17 per source; the augmentation and shift sources hold only the modality they contain). 247 (source, encoder) caches in total.

### Identity sanity EER (%, lower is better)

Same-identity vs different-identity pairs inside one modality (`sanity_eer` in `extract_report.json`). Attribute caches are not identity features; their EERs are about 20 to 50 and only show that the columns are not constant. `moorlee_gender` is a single probability column, so 50.0 is expected.

| Encoder | challenge | mavv2 | vox2dev_3 | vox2test |
|---|---:|---:|---:|---:|
| `senet50_vggface2` | 4.38 | 1.98 | 2.72 | 3.30 |
| `facenet` | 4.87 | 2.20 | 2.89 | 2.88 |
| `arcface_r50` | 2.35 | 0.56 | 2.41 | 0.98 |
| `arcface_r100` | 2.29 | 0.58 | 2.57 | 1.04 |
| `adaface_ir101` | 2.32 | 0.56 | 3.59 | 1.04 |
| `adaface_ir50` | 2.29 | 0.53 | 2.81 | 1.06 |
| `wespeaker_r293` | 4.37 | 2.55 | 1.61 | 1.13 |
| `wespeaker_r34` | 4.81 | 2.72 | 2.65 | 1.45 |
| `ecapa_sb` | 5.93 | 3.39 | 1.28 | 1.56 |
| `wavlm_sv` | 13.56 | 14.25 | 7.84 | 5.13 |
| `ecapa_org` | 5.22 | 4.12 | 2.16 | 1.85 |

Face-face EER is 1 to 5% and voice-voice 1 to 6% except `wavlm_sv` (5 to 14%, the weakest speaker model here).  Challenge faces are loose crops and its clips are short; the EER gap to vox2test is not isolated to either cause.

### Decisions (see Data notes above)

- VoxCeleb2 dev keeps every non-English clip and a deterministic 10% of the English ones; the rest are listed in `dropped.parquet` with reason `english_sampled`.
- VoxBlink2 keeps non-English clips only; the fetch is ongoing and gated by YouTube sign-in limits.
- MAV-Celeb repeated frames are deduplicated by sha1 (v1: 278,610 files to 49,720 faces; v2: 371,626 files to 37,603); `items_face.parquet` maps every file to its row.
- `ecapa_org` is not L2-normalised (organiser recipe); normalise before use.
- Bengali-language clips (VoxLingua107 top-1) are dropped from every external source.

### How to load

```python
from pathlib import Path
from flag.features import cache
index, emb, meta = cache.read("wespeaker_r293", Path("tailor_data/features/vox2dev_1"))
```

`index` has one row per unique sha1 and `emb_row` into `emb`. `items_face.parquet` / `items_voice.parquet` map every original file (`uid`, `identity`, ...) to its `sha1`, so join `items_*` to `index` on sha1 to get per-file embeddings. For challenge, augmentation and shift data the nym-style per-list parquet files are in `tailor_data/nym_layout/{face,voice}/<encoder>/` (for example `dev_gender_Bangla_arcface_r50.parquet`, `train_aug_flip_arcface_r50.parquet`). Catalog: `tailor_data/reports/catalog.parquet`.
