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
  = VoxLingua107 top-1); dropped clips are listed in `dropped.parquet` with reason `english_sampled`.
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
