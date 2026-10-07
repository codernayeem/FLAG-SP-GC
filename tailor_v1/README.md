# tailor_v1: heads on frozen embeddings (closed 2026-10-07)

Trains face and voice projection heads on the tailor_v0 embeddings (`tailor_data/features/`), scores the dev lists, and
reads local CV and the ground-truth estimator for every run. Successor: `tailor_v2/`.

## Result
| System | EST | ng_en | ng_bn | g_en | g_bn | CV |
|---|---:|---:|---:|---:|---:|---:|
| `e3_clip_fc7` on **CodaBench** (dev, ledger p013, 2026-10-07) | **23.16** | 20.04 | 17.92 | 26.07 | 28.61 | |
| `e3_clip_fc7` (ensemble, submitted as ledger p013, `subs/tailor_v1_e3_clip_fc7.zip`) | 25.75 | 24.80 | 19.77 | 29.53 | 28.88 | 20.34 |
| `configs/final_single.yaml` (run s11_tau05) | 26.16 | 25.99 | 20.77 | 29.53 | 28.34 | 20.23 |

EST = estimator (not CodaBench). On p013 the estimator was 2.6 points pessimistic (ng_en -4.8, g_bn -0.3). CV = local validation v3. Seed noise on EST is about 1 point.
`e3_clip_fc7` = unweighted mean of the similarities of `s8_tau05` (faces facenet + senet50_vggface2 + clip_vitl14) and
`s10_fnfc7_tau05` (faces facenet + vggface_fc7), both with voices wespeaker_r293 + ecapa_sb + wespeaker_r34.

## System
- Each encoder block L2-normalised, scaled 1/sqrt(k), concatenated; per-block training mean subtracted (`model.center`).
- One linear layer per modality (input dropout 0.7) to 256-d, L2. Symmetric InfoNCE, tau 0.05, batch 512 distinct
  identities (one face, one voice each), AdamW 1e-3, 4,000 steps; about 1 min on the RTX 4070.
- Data: FLAG train (+ augmented copies), MAV-Celeb v1/v2/v3, VoxCeleb1 test, VoxCeleb2 test + dev, VoxBlink2 subset;
  Bengali-LID voice clips dropped; 502 identities held out for CV.
- Scoring per pair, training statistics only (no Tier A): gender lists project out the training male-female direction;
  no_gender lists add 0.03 x P(same gender) (MiVOLO, audeering); all lists add 0.06 x age agreement
  (-|face age - voice age mapped by a linear fit on training identities| / 10).

## What moved the estimator (full table: `STATUS.md`, notes: `NOTES.md`)
- Face encoder choice is the main lever: face-ID encoders (ArcFace, AdaFace) 40+, FaceNet / SENet about 28.5, image-text
  encoders (CLIP ViT-L/H, FaRL) about 26 to 26.5, with fc7 alongside. DINOv2 and SigLIP2 do not help.
- Small gains: age agreement (about 0.4), tau 0.05, ensembling heads on different face encoders (about 0.5).
- No gain: MLP towers / the SupCon recipe, AAM, same-gender negatives, voice window augmentation, WavLM, language-ID
  voice embedding, attribute inputs, more steps, dim 512, seed ensembles.
- Fine-tuning the last 4 CLIP ViT-L blocks on all 694k faces (`tv1.finetune`, ft0): CV 20.31 (flat), EST 28.35 (worse,
  g_bn 33.4). Overfits the training identities; needs much stronger regularisation if retried.

## Code
`tv1/`: `data` (banks, dev pairs), `split` (validation v3), `model`, `train`, `score`, `attrs` (age agreement), `run`
(one experiment), `sweep`, `ensemble`, `finetune` (+ `dump_faces`, JPEG faces in `tailor_data/images/`), `estimate`,
`status`. Commands:

    python -m tv1.run tailor_v1/configs/final_single.yaml --name X [--set k=v ...]
    python -m tv1.sweep tailor_v1/sweeps/s12.yaml
    python -m tv1.ensemble NAME run1 run2 [--z]
    python -m tv1.status            # rewrites STATUS.md from results.csv

`cache/` (gitignored) holds rebuildable banks; only those of the systems above were kept on 2026-10-07.

## Operational lessons
- RAM (15 GB) is the binding limit. The face extraction (14 workers), the face dump and fc7-bank training must run one
  at a time; worker pools that read many VoxCeleb2 zips grow to about 1.6 GB each (dump one source per process).
- `print` to a redirected file is buffered: launch long jobs with `PYTHONUNBUFFERED=1`.
- `pgrep -f` / `pkill -f` patterns match the calling shell when the command text contains them; find PIDs first, kill by number.
- WSL went down twice during runs (2026-10-06 15:48, 2026-10-07 before 10:58); all long jobs are resumable.
