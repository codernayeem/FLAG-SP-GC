# Frozen systems (how each submitted system was made, and how to score new data with it)

Code: `tv2/system.py`. A system is write-once in `tailor_data/systems/<name>/` (read-only, local only). The off-disk
copy is an AES-256 password zip `E:\FLAG27_archive\systems\<name>.zip` (delete-protected; open with 7-Zip; password
held by the user, not stored here). Contents: `system.json` (members per track, configs, file
sha256, git sha, row snapshot), and per member `seed<k>.pt` (trained head) + `seed<k>_stats.npz` (frozen scoring
statistics from training rows: gender directions, voice-to-face age calibration).

## p019_fam6_s1sp50_full (CodaBench 17.90, best so far; 2026-10-09)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-09) | **14.09** | **15.22** | **19.14** | **23.16** | **17.90** |
| estimator (not CodaBench) | 19.64 | 19.49 | 23.01 | 23.43 | 21.39 |
- Zip: `subs/tailor_v3_fam6_s1sp50_full.zip` (ledger p019). Family run `tailor_v3/runs/20261009T045218Z_fam6_s1sp50_full`
  (`TV_ROOT=tailor_v3`); holdout twin family `fam6_s1sp50` CV 16.69 / EST 21.75 (p018 twin 16.85 / 22.06).
- p018 (same 4 heads, seeds 0-2, two-phase schedule, scoring) with two data changes:
  1. VoxBlink2 snapshot s1: 16,014 face / 15,971 voice rows (`--snapshot voxblink2:voice=15971,face=16014`), 1,697
     South Asian VoxBlink2 speakers (p018: 608).
  2. South Asian ids in two groups, so the new VoxBlink2 speakers do not dilute the VoxCeleb2 ones:
     `train.id_groups={sa: idsets/vox2dev_southasia.txt, savb: idsets/vb2_southasia_s1.txt}` (copies in the system's
     `idsets/`), shares flag 0.2, mavv1 0.05, mavv3 0.05, vox2dev 0.4, vox2test 0.05, voxblink2 0.05, sa 0.1, savb 0.1;
     from 85% of the steps: flag 0.3, mavv1 0.05, mavv3 0.05, vox2dev 0.05, vox2test 0.025, voxblink2 0.025, sa 0.25,
     savb 0.25.
- Retrain: `tailor_v3/sweeps/s3_family.sh` (the `_full` half). Rescore: `TV_ROOT=tailor_v3 python -m tv2.system verify
  p019_fam6_s1sp50_full --zip subs/tailor_v3_fam6_s1sp50_full.zip` (2026-10-09: members within 4e-8, zip 1e-6).

## p018_fam6_l85_full (estimator 21.71, 2026-10-09; awaiting CodaBench)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| estimator (not CodaBench) | 20.24 | 19.06 | 23.83 | 23.71 | 21.71 |
- Zip: `subs/tailor_v3_fam6_l85_full.zip` (ledger p018). Family run `tailor_v3/runs/20261009T001855Z_fam6_l85_full`
  (tailor_v3 = `TV_ROOT=tailor_v3`); holdout twin family `fam6_l85` CV 16.85 / EST 22.06.
- Exactly p017 (same 4 heads, data snapshot, South Asian ids and shares, seeds 0-2, scoring) plus a two-phase
  sampling schedule: from 85% of the steps on, identities are drawn with shares flag 0.3, mavv1 0.05, mavv3 0.05,
  vox2dev 0.05, vox2test 0.025, voxblink2 0.025, sa 0.5 (`train.late={from: 0.85, shares: {...}}`).
- Retrain: `tailor_v3/sweeps/n3_family.sh` (the `_full` half). Rescore: `TV_ROOT=tailor_v3 python -m tv2.system verify
  p018_fam6_l85_full --zip subs/tailor_v3_fam6_l85_full.zip` (2026-10-09: members within 6e-8, zip 1e-6).

## p017_fam6_sa20_full (CodaBench 18.63, 2026-10-09)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-09) | **14.68** | **15.08** | **21.18** | **23.57** | **18.63** |
| estimator (not CodaBench) | 20.24 | 19.06 | 24.85 | 24.80 | 22.24 |
- Zip: `subs/tailor_v2_fam6_sa20_full.zip` (ledger p017). Family run `tailor_v2/runs/20261008T212929Z_fam6_sa20_full`;
  holdout twin family `fam6_sa20` CV 16.95 / EST 22.70.
- Same 4 heads, recipe and scoring as p016, all identities (`holdout: false`), with two training-data changes:
  1. VoxBlink2 snapshot 12,714 face / 12,686 voice rows (3,313 speakers; p016 had 1,314).
  2. South Asian identities as their own batch share 0.2 (`train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}`,
     shares flag 0.2, mavv1 0.05, mavv3 0.05, vox2dev 0.4, vox2test 0.05, voxblink2 0.05, sa 0.2). The 1,063 ids:
     VoxBlink2 language folders hi ur ta te ml mr gu pa ne si kn sd (608) + VoxCeleb2 dev speakers whose non-English
     clips are mostly South Asian by VoxLingua LID (455; at least 3 such clips and half of the non-English ones).
     Found automatically from language labels, no identity lookup. Copies of the id files: `idsets/` in the system.
- Retrain: `tailor_v2/sweeps/q_sa20_fam.sh` (the `_full` half). Rescore: `python -m tv2.system verify
  p017_fam6_sa20_full --zip subs/tailor_v2_fam6_sa20_full.zip` (2026-10-09: members within 5e-8, zip 1e-6).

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
`tv2/evallists.py` (folder of FLAG-style lists: `<track>/<Lang>_test.txt`, lines `<pair_id> <voice> <face>`):
```
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python -m tv2.evallists register eval <folder>   # source lists_eval
... -m tv2.evallists extract eval            # all tailor_v0 passes + finalize (GPU, resumable; about 20 min for dev size)
... -m tv2.evallists score eval p016_fam6_l12_full --out subs/<name>.zip
```
Dry run 2026-10-09 (dev lists registered as `lists_devdry`, extracted from the raw files, scored by the frozen system):
max |score diff| vs `subs/tailor_v2_fam6_l12_full.zip` 4.9e-4 (GPU extraction jitter), estimator cells identical
(21.23 / 19.91 / 26.17 / 25.61). Encoders and checkpoints are pinned in the code and in `docs/declarations.md`.
Every pair is scored on its own from fixed models and training-only statistics (no Tier A or B).
