# Impact of external datasets and encoders (GT estimator, 2026-10-07)

Delta = variant minus base in mean EER (points). Negative = better. Each row is a controlled pair (same recipe,
one change), 3-5 seeds; run-to-run noise is about 0.5-1 point, so |delta| < 0.7 means "no clear effect".
All pairs, per cell: `out/impact.csv` (built by `tailor/impact.py` from `out/results.csv`).
"small" = 184 training identities (FLAG + MAV v1/v3); "6k" = with VoxCeleb2-dev.

## External datasets

| Dataset (languages) | Identities | Effect on overall | Where it helps / hurts | Verdict |
|---|---:|---|---|---|
| VoxCeleb2-dev (multilingual, Bengali-LID dropped) | ~5,990 | no clean pair; family ensemble b1 -> b1 + tailor heads: 28.14 -> 26.62 (-1.5); CodaBench 26.27 -> 23.17 with it | all cells; also enables r100, hard batches, within-gender term | **largest gain, keep** |
| MAV-Celeb v1 (Urdu/English) | 64 | +0.2 (alone) | NG-Bn -0.9, G-En +1.8 | neutral alone |
| MAV-Celeb v1 + v3 (German/English) | 114 | -0.7 (small heads) | NG-Bn -3.6 (Bangla cells), G-En +1.8 | helps with small data |
| MAV-Celeb v1 + v3 with VoxCeleb2-dev present | | removing them: -1.7 (but FLAG share also rose 0.3 -> 0.5) | NG-En -3.6 when removed | not needed once vox2dev is in (confounded) |
| MAV-Celeb v2 (Hindi/English) | 84 | **+2.0** | NG-En +3.8, G-En +2.9 | **hurts, drop** |
| VoxCeleb2 test (mostly English) | 118 | -1.4 (linear) / -0.3 (MLP) / +0.2 (with MAV v2) | NG-En -1.6 to -2.0 | small gain with small data |
| VoxCeleb2 test + VoxBlink2 at 0.1 each (6k setting) | 118 + 1,314 | +0.1 / -0.4 / +0.3 | G-En -1.2 to -1.6, mixed elsewhere | neutral |
| VoxBlink2 share 0.1 -> 0.2 | | -0.15 | | neutral |
| FLAG train itself (removed, vox2dev only) | 70 | +0.9 when removed | all cells | keep, at a low share (0.1-0.3) |
| FLAG train share 0.3 -> 0.1 | | -0.3 | G-Bn -1.4 | slight gain |
| FLAG augmented copies (faces / faces + voices) | | +1.5 / +0.9 | all | hurts, drop |

## Face encoders

| Encoder | Effect | Context | Verdict |
|---|---|---|---|
| FaceNet (VGGFace2) | replaces VGGFace fc7: 38.5 -> 31.2 (-7.3); removing it from fnet+r100: +2.4 | all | **core, keep** |
| VGGFace fc7 (master) | -1.3 added to FaceNet (small data, G-Bn -4.0); +0.5 / +1.4 with vox2dev (only FLAG has it) | | helps only without vox2dev |
| ArcFace r100 (Glint360K) | +0.1 with 184 ids; **-2.4** replacing VGG with 6k ids | needs many identities | **keep (6k setting)** |
| SENet50-VGGFace2 | -0.8 (to FaceNet), -0.5 (to fnet+r100), +0.5 (G family) | | small / neutral |
| AdaFace IR101 | +0.4 / +1.0 added; +0.2 replacing r100 | | neutral to worse |
| ArcFace r50 (WebFace600K) | +1.0 / +1.7 | | worse |
| ViT age embedding (768-d) | -0.7 | linear, small data | small gain, superseded by attributes |
| Handcrafted image/audio stats | -0.2 | | neutral |

## Voice encoders

| Encoder | Effect | Context | Verdict |
|---|---|---|---|
| WeSpeaker ResNet293 (VoxCeleb2) | replaces ECAPA: **-2.1** (NG-En -3.8, G-En -3.3) | | **core, keep** |
| ECAPA SpeechBrain | +0.3 added to WeSpeaker (linear); in every best MLP | | small, kept for diversity |
| WeSpeaker ResNet34 | -0.7 / +0.9 / -0.6 | | neutral |
| ECAPA organiser recipe | -0.1 | | neutral |
| WavLM-base-plus-SV | +1.4 / +1.1 (Bangla cells +2.6 to +3.3) | | **hurts, drop** |
| Language-ID embedding (CommonLanguage) | +1.7 / +1.2 | | **hurts, drop** |
| Language-ID probabilities | +1.3 / +0.7 | | hurts |

## Attributes (both sides)

| Input | Effect | Verdict |
|---|---|---|
| Age + gender attributes (MiVOLO face, audeering voice), z-scored | -0.7 (NG-En -1.0, G-En -1.2) | keep |
| Explicit gender agreement cue (score + 0.03, no-gender lists only) | NG-En about -1 | keep on NG track |

## Training choices with the largest effects (for comparison)

| Change | Effect |
|---|---|
| 200k -> 50k pairs per epoch (less FLAG memorisation) | -1.0 |
| Hard identity batches 0.3 + voice windows 0.3 (NG family) | 27.26 -> 26.26 (-1.0) |
| Within-gender term + hard batches (G family) | G cells -2 to -3 vs plain heads |
| Per-track ensembles of families | single best ~25.7 -> ensemble; CodaBench 23.17 (s05) |

Caveat: chosen on 30 dev identities with ~9% label noise; the estimator runs 2-3 points above CodaBench.
