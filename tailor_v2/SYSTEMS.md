# Frozen systems (how each submitted system was made, and how to score new data with it)

Code: `tv2/system.py`. A system is write-once in `tailor_data/systems/<name>/` (read-only) with a second copy in
`E:\FLAG27_archive\systems\<name>\` (delete-protected). Contents: `system.json` (members per track, configs, file
sha256, git sha, row snapshot), and per member `seed<k>.pt` (trained head) + `seed<k>_stats.npz` (frozen scoring
statistics from training rows: gender directions, voice-to-face age calibration).

## p016_fam6_l12_full (CodaBench 19.90, 2026-10-08)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| CodaBench (ledger p016) | 16.27 | 15.65 | 23.42 | 24.25 | **19.90** |
| estimator (not CodaBench) | 21.23 | 19.91 | 26.17 | 25.61 | 23.23 |

- Zip: `subs/tailor_v2_fam6_l12_full.zip` (commit 49e74d9). Run dir of the family: `tailor_v2/runs/20261008T033124Z_fam6_cvtop4_l12_full`.
- System: mean of 4 heads on both tracks, each head = mean of 3 seeds (0, 1, 2), all trained on ALL identities (`holdout: false`):

| Member | Faces | Voices | Recipe |
|---|---|---|---|
| p2r1_fn_r100_clip_l12_full | facenet, arcface_r100, clip_vitl14 | wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12 | R1m |
| p2r1_fn_r100_fc7_clip_l12_full | facenet, arcface_r100, vggface_fc7, clip_vitl14 | same | R1m |
| p2r1_mlp_l12_full | facenet, vggface_fc7, clip_vitl14 | same | R1m + MLP 1024 |
| p2r1_fn_farl_cliph_l12_full | facenet, farl_b16, clip_vith14 | same | R1m |

  R1m (`configs/r1m.yaml`): linear towers to 256-d, InfoNCE tau 0.05, 4,000 steps x 512 identities, shares FLAG 0.2 /
  MAV v1 0.05 / MAV v3 0.05 / VoxCeleb2 dev 0.5 / VoxCeleb2 test 0.1 / VoxBlink2 0.1, no augmented FLAG copies.
  Scoring (`tv1/score.py`): degender on gender lists, + 0.03 x P(same gender) on no_gender lists, + 0.06 x age
  agreement (MiVOLO face age vs calibrated audeering voice age) on both. No test statistics anywhere.
- Training data snapshot: VoxBlink2 had 8,764 voice / 8,777 face rows at training time (the fetch has grown since).
  Snapshot = the first N rows (rows are appended; verified bit-exact against the old bank cache).

### Rescore (exact)
```
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python -m tv2.system verify p016_fam6_l12_full --zip subs/tailor_v2_fam6_l12_full.zip
```
Result 2026-10-08: member dev similarities within 5e-8 of the stored run outputs, zip within 1e-6 (print precision),
estimator 23.23 again. Needs only the system folder and the dev features (`tailor_data/features/challenge`).

### Retrain (same recipe; GPU training is not bit-exact, the saved models are the reference)
For each member m (configs in `tailor_v2/configs/p4fam/<m>_l12.yaml`):
```
PYTHONPATH=tailor_v1:tailor_v2 .venv/bin/python -m tv2.run tailor_v2/configs/p4fam/<m>_l12.yaml --name <m>_l12_full \
  --set holdout=false "rows_snapshot={voxblink2: {voice: 8764, face: 8777}}"
PYTHONPATH=tailor_v1:tailor_v2 .venv/bin/python -m tv2.family fam6_cvtop4_l12_full --ng <4 members> --g <4 members>
```
(The original runs had no rows_snapshot key: it was not needed then, VoxBlink2 had exactly those rows.)

### Score a new test set (e.g. the eval lists of 11 Nov, or another dataset)
1. Features: add the files as a feature source in `tailor_v0/tailor/sources.py` (like `challenge`), then run the
   tailor_v0 passes for it: `python -m tailor.extract <src> --pass <p>` for p in voice, vattr, face, fattr, fgen,
   fgen2, vgen, then `--pass finalize`, `finalize_fgen`, `finalize_fgen2`, `finalize_vgen`. Encoders and
   checkpoints are pinned in the code and in `docs/declarations.md`.
2. Pairs: a parquet with `face_sha1`, `voice_sha1` (sha1 of the file bytes) and `track` (no_gender | gender).
3. `python -m tv2.system score p016_fam6_l12_full --source <src> --pairs pairs.parquet --out sims.parquet`;
   column `sim` is the similarity (higher = same). Write the submission with `flag.submit` (applies SCORE_SIGN).
Every pair is scored on its own from fixed models and training-only statistics (no Tier A or B).
