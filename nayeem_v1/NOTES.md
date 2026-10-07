# nayeem_sub20: inductive push on the GT estimator

Entry point, file map and how to run: [README.md](README.md). Impact table: [IMPACT.md](IMPACT.md).
This file is the chronological lab notebook (newest rounds at the bottom).

Goal (user, 2026-10-05): overall EER < 20 on `ground_truth_estimator/evaluate_submission.py`.
Hard rule: no test-time adaptation, no clustering of dev/eval data. Every pair is scored from its own
face and voice embeddings with fixed weights; no per-list statistics.

GT use: `ground_truth_labels.json` is read only as pair_id -> label for scoring (lib.score_gt).
It never feeds training and never leaves this machine (Kaggle kernels only return score files).
Caveat: model and fusion choices are made on these labels, so the reported numbers are optimistic
for the eval phase (new identities). The GT itself scored 9.07 on CodaBench, i.e. about 9% label noise.

## Layout
- `lib.py` loaders (master embeddings, row order = manifests), EER, GT scorer, zip writer (SCORE_SIGN = -1)
- `heads.py` cross-modal heads (linear / MLP, supervised cross-modal contrastive, optional proto/adversary)
- `run.py` run configs, cache dev scores in `out/scores/<tag>.npz`, log `out/results.csv`; `--eval <dir>` scores pulled npz
- `cues.py`, `gender.py` explicit gender-agreement and age-match cues (trained on train rows only)
- `final.py` compose per-track ensemble + cues, write zip, run the official estimator
- `kaggle/vox2dev/` GPU kernel: VoxCeleb2-dev range-read extraction + FLAG re-extraction (CLIP-L faces)
- `kaggle/heads/` CPU runner for head sweeps (dataset `nsub20-code`)
- `handcrafted.py`, `cca.py` tried, not useful (see below)

## Results (GT estimator, overall = mean of 4 cells)
| system | NG-En | NG-Bn | G-En | G-Bn | overall |
|---|---:|---:|---:|---:|---:|
| VGG + WeSpeaker linear head (old default) | 34.7 | 39.0 | 36.9 | 43.5 | 38.5 |
| gender agreement only | 32.3 | 34.0 | 47.3 | 48.1 | 40.4 |
| FaceNet + WeSpeaker linear | 29.4 | 27.2 | 33.8 | 34.6 | 31.2 |
| FaceNet + VGG / WeSpeaker + ECAPA, MLP 1024 drop 0.6, + MAV v1/v3 (m2) | 29.2 | 21.5 | 33.4 | 30.0 | 28.5 |
| s01: mean of 6 heads + gender cue on NG track | 27.0 | 22.2 | 33.4 | 33.0 | 28.89 |
| s02: mean of 10 heads + gender cue 0.03 on NG track | 26.2 | 21.2 | 32.4 | 30.7 | 27.61 |
| s02 on **CodaBench** (real dev labels, 2026-10-05) | 21.03 | 20.48 | 31.98 | 31.61 | **26.27** |

Findings
- Face encoder matters most: FaceNet (VGGFace2) >> VGGFace fc7 > ArcFace / AdaFace / buffalo (identity-sharp encoders are worst).
- MLP with heavy dropout beats linear once external identities are added.
- External ids help mostly Bangla cells (NG-Bn 27 -> 21-24).
- Handcrafted channel / background statistics: near chance within gender (no same-video shortcut).
- Closed-form CCA: worse than SGD heads (best 32.5).
- Explicit age match (face ViT-age vs voice ridge): helps English, hurts Bangla; net zero.
- Gender-homogeneous batches: G-Bn better, G-En worse; inconclusive.

## State 2026-10-07 (review before the Kaggle push)

### Where the numbers stand
- Best real result: s02 = **26.27 CodaBench** (21.03 / 20.48 / 31.98 / 31.61), 27.61 on the GT estimator.
  The estimator runs about 1.3 points above CodaBench, almost all of it in NG-En.
- Best single head on the estimator: b1_h2048 28.27, b1_d128 28.35, b1_adv03 28.37 (5 seeds, batch b1).
- Gap to target (< 20 on the estimator): about 7.6 points of mean EER. NG cells are at 21-26, gender cells
  at 31-32 on CodaBench. The gender cells (same-gender negatives) are the main gap.
- Batch b2 (2026-10-06, adds MAV-Celeb v2 Hindi to b1): every config got worse, 30.4-31.8 vs 28.3-28.9.
  NG-En lost about 3.8 points and G-En about 2.9; NG-Bn unchanged. Do not add mavv2 as-is.

### Data inventory
- Kaggle `nayeem898/flag-2027-master-embeddings` (0.65 GB): FLAG train/dev + MAV v1/v3 + vox2test, encoders
  vgg fc7, facenet, r100, adaface, wespeaker, ecapa, wavlm, vit-age. This is what `lib.py` reads today.
- Local only, `flag27_embeddings_tailor_v0/` (14 GB, sha1-keyed, README there). Not on Kaggle.
  `kaggle_staging/flag27_tailor_multilingual_core/` (2.4 GB, no vox2dev) is staged but was never uploaded.
- Identity counts (facenet / wespeaker_r293 index): FLAG train 70, mavv1 64, mavv2 84, mavv3 50, vox2test 118,
  vox1test 40, voxblink2 1,314 (about 7 clips each), **vox2dev 1..6: about 5,990 identities, about 492k
  face-voice items** (Bengali-LID items already dropped; German, French, English, Hindi lead).
- Current heads train on 70 + 64 + 50 = 184 identities. vox2dev is about 30x more. This is the largest unused lever.
- tailor_v0 has no vggface fc7 (fnet + vgg was the best face pair). Substitute: senet50_vggface2 (2048-d).
- The old `kaggle/vox2dev` CLIP re-extraction kernel was too slow (0.5 clips/s, stopped at 2.5k/24k clips);
  superseded by tailor_v0 vox2dev.

### Gaps
1. Identity scale: no head has seen vox2dev. Needs a Kaggle upload (slim: no windows.npy).
2. Loader: `lib.py` reads master-embedding parquet files by row order; tailor_v0 is sha1-keyed. Need a tailor
   loader and a parity check (tailor facenet vs master fnet on FLAG rows) before mixing.
3. Gender cells: no cue beyond gender helps within-gender ranking. Adversary +0.3 helps G cells a little.
   vox2dev has no gender labels; mivolo_v2 / audeering attributes can give train-side pseudo gender.
4. Source balance: mavv2 hurt English cells, so large external sets need per-source sampling weights.
5. Selection bias: every choice is made on 30 dev identities with ~9% label noise. Expect eval to be worse.

### Plan (Kaggle only; no local training; no test-time adaptation)
- Upload `flag27-tailor-slim`: challenge, mavv1, mavv3, vox2test, vox1test, voxblink2, vox2dev_1..6 with
  facenet, senet50_vggface2, wespeaker_r293, wespeaker_r34, ecapa_sb, ecapa_org, mivolo_v2,
  audeering_age_gender + items/manifest parquet (about 7 GB).
- GPU session 1: tailor loader parity run (b1_base on tailor features), then + vox2dev with source weights.
- GPU session 2: face variants (fnet, fnet+senet50) and voice variants (r293+ecapa_sb, +r34, +ecapa_org),
  gender-track variants (adversary, pseudo-gender same-gender negatives from vox2dev).
- Compose per track with `final.py`, check on the estimator, user uploads the best zip; record in memory.

## tailor/ (2026-10-07): heads on flag27_embeddings_tailor_v0 incl. VoxCeleb2-dev
- `tailor/pack.py` builds a flat pack (5.65 GB, 251 files, Kaggle private dataset `nsub20-tailor-pack`):
  sha1-keyed emb/idx per (source, encoder) + `<src>__pairs.parquet` + `dev__pairs.parquet` (official list order).
  FLAG train/dev files missing from tailor `items_*` (byte duplicates) are hashed from `dataset/`.
  MAV pairs: each voice with up to 4 distinct frames of its own video. VGG fc7 (master) re-keyed by sha1, FLAG only.
- Parity: tailor facenet == master fnet (cos 1.0); wespeaker/ecapa differ (VAD + windows), median cos 0.98.
- `tailor/th.py` trainer (GPU/CPU): unique-row blocks + pair indices; per-source epoch shares; zero block for
  an encoder a source lacks (vgg on external sets); pseudo-gender for external pairs = mean of face mivolo
  p_male and voice audeering p_male, kept only if < 0.2 or > 0.8 (on FLAG train: 99.5% / 98.5% accurate).
  Reports a held-out vox1test cross-modal EER (same-gender negatives) next to the dev scores.
- `tailor/audit.py`: report-only check of how close dev faces/voices are to external training items.
- `tailor/kpush.py <batch> cfg_<batch>.py [--cpu] [--audit]`, pull with `../kaggle/wait_pull.sh`, score with
  `tailor/evalpull.py` (adds rows to out/results.csv and copies npz to out/scores for final.py).

### Results 2026-10-07 (Kaggle GPU batches t1-t8, 3 seeds each, GT estimator)
| system | NG-En | NG-Bn | G-En | G-Bn | overall |
|---|---:|---:|---:|---:|---:|
| t1_par: b1 recipe on tailor data, natural sampling (FLAG only 7% of pairs) | 31.94 | 31.01 | 39.92 | 44.01 | 36.72 |
| t1_v2only: VoxCeleb2-dev only, no FLAG data | 28.97 | 23.33 | 37.88 | 34.60 | 31.20 |
| t2_r100: fnet+r100 / wes+ecapa, FLAG .3 MAV .2 vox2dev .5, 200k pairs/epoch | 27.58 | 21.91 | 35.23 | 32.83 | 29.39 |
| t3_e50k: same, 50k pairs/epoch (less FLAG exposure) | 26.59 | 20.34 | 35.03 | 31.47 | 28.36 |
| t5_attr_mix: + age/gender attribute inputs, mixed sources | 26.98 | 20.06 | 32.18 | 29.84 | 27.26 |
| t6_wg1: + within-gender supcon term (G-track head) | 29.56 | 21.19 | 31.57 | 30.65 | 28.25 |
| t8_d128: attributes, mixed sources, dim 128 (best single) | 26.79 | 19.20 | 30.75 | 29.84 | 26.64 |
| s03: mean of 8 b1 + 9 tailor heads, gender cue 0.03 on NG | 26.39 | 19.77 | 31.77 | 28.47 | 26.60 |
| **s04_track**: NG = b1 + tailor + attribute heads (+ cue 0.03); G = b1 + within-gender heads | 25.99 | 19.63 | 29.53 | 27.66 | **25.70** |
| s05_track_all: s04 families + all t7 (G) / t8 (NG) heads | 25.99 | 19.35 | 29.53 | 28.61 | 25.87 |

Findings
- More training steps on the mixed data over-train FLAG train (memorisation): 50k pairs/epoch beats 200k.
- With 6k identities, ArcFace-r100 now helps (fnet+r100 > fnet+vgg); with 184 identities it hurt.
- Attribute inputs (mivolo age + p_male, audeering age + gender probs, z-scored, block norm 0.5) give about 1 point.
- Within-gender supcon (cross-gender negatives masked) improves G cells by 1-2 points, costs NG cells: use for the G track only.
- Tailor heads and master-feature b1 heads are complementary (ensemble -1.5 vs either family).
- Ensembles saturate around 25.7-26.0; more heads of the same kind do not help.
- vox1test (held out, same-gender negatives) EER moves with source mix but does not rank dev systems well.
- Leakage audit (arcface r100, report only): 10.7% of dev faces have an external neighbour with cos > 0.6
  (FLAG train reference 5.4%), concentrated in vox2dev_3/4 (5%). Some dev identities may also be in VoxCeleb2-dev,
  so part of the vox2dev gain on dev may not carry over to eval.
- Selection caveat: family choices per track were made on the 30-identity GT; expect eval to be worse.

### Round 2 (2026-10-07, after CodaBench s04 23.77 / s05 23.17)
CodaBench vs estimator: s04 25.70 est -> 23.77, s05 25.87 est -> 23.17. The estimator runs 2-3 points high and
ranked them in reverse: the broad family ensemble (s05) beats the hand-picked one. Families, not heads, are the unit.

New training options in `tailor/th.py` (all training-side only):
- `hard_batches` / `hard_ids`: a fraction of batches built from one anchor identity and its nearest same-gender
  identities (centroid cosine, face + voice), bs // hard_ids pairs each.
- `win_p`: replace a training voice by one of its 3 s window embeddings (dataset `nsub20-tailor-win`).
- extra encoders `ada` (adaface_ir101), `r50`, `lid` / `lidp` (CommonLanguage LID; 45 languages, no Bengali),
  dataset `nsub20-tailor-extra`.
- `heads.py` got `wg` too (batch b3, master features).

| head (3 seeds) | NG-En | NG-Bn | G-En | G-Bn | overall | vox1t |
|---|---:|---:|---:|---:|---:|---:|
| t9_hb03_win03 (NG family + hard 0.3 + windows 0.3) | 25.99 | 18.78 | 30.14 | 30.11 | 26.26 | 23.45 |
| t10_wg05_hb06 (G family, wg 0.5 + hard 0.6) | 26.59 | 19.63 | 29.94 | 27.79 | 25.99 | 21.38 |
| t11_wg03 (wg 0.3 + hard 0.6) | 26.59 | 19.49 | 29.94 | 27.79 | 25.95 | 21.27 |
| t12_e30k (NG family, hard + windows, 30k pairs/epoch) | 25.79 | 18.49 | 29.53 | 29.16 | 25.74 | 23.87 |

- Hard batches: best single heads move from 26.6 to 25.7 and held-out vox1test EER from ~25 to ~21.
- Windows: small gain on top of hard batches.
- adaface / arcface r50: neutral; language-ID inputs: worse (t13/t14). b3 (wg on master features, 184 ids): worse.
- Estimator ensembles saturate at 25.6-25.9 whatever the mix.
- Candidates: `out/subs/s06_all.zip` (all families: NG 58 heads, G 48 heads, est 25.70) and
  `out/subs/s07_hb.zip` (b1 + hard-batch families only: 33 / 33 heads, est 25.70). Families in `tailor/fam.py`.

### Round 3 (2026-10-07/08, after CodaBench s06 22.52 / s07 22.88)
- s06 (all families) 22.52 beat s07 (b1 + hard-batch families) 22.88 at equal estimator 25.70: broad wins again.
- t15/t16: re-runs of the best NG / G configs with new seeds (`seed0=10`), plus two new options:
  - `dev_windows` / `score_windows`: each dev pair also scored from its own voice's 3 s windows (mean of window
    cosines `_wm`, cosine to mean window embedding `_we`). No gain (equal or 0.1-0.5 worse). Dropped.
  - `hard_age`: hard-batch neighbours penalised by identity age gap. Worse on dev and on vox1test
    (24-26 vs 21-22). Dropped.
- Seed noise: identical configs with new seeds land 0.5-1.0 worse than the originals (t12_e30k 25.74 vs
  t15_e30k 26.49; t11_wg03 25.95 vs t16_wg03 27.01). Single-head gaps under ~1 point are noise; the earlier
  "best" heads were partly selected luck. Another reason to prefer broad ensembles.
- s08_all_reruns = s06 + t15/t16 plain re-runs (NG 64 heads, G 52 heads): estimator 25.59 (s06 25.70).

### Round 4 (2026-10-08, after CodaBench s08 22.47)
VoxBlink2 check (t17, 3 seeds, seed0=20; NG base = t12_e30k recipe, G base = t16_mix_win03 recipe):
| config | NG fam overall | G fam overall | vox1t (NG / G) |
|---|---:|---:|---|
| VoxBlink2 0 (share to VoxCeleb2-dev) | 27.96 | 27.22 | 23.95 / 21.83 |
| VoxBlink2 0.1 (current) | 27.25 | 26.10 | 24.20 / 21.93 |
| VoxBlink2 0.2 | 27.27 | - | 24.67 / - |
| VoxBlink2 0.1, cleaned (45 of 1,314 ids dropped by label-free rule) | 26.92 | 26.16 | 23.78 / 22.38 |
VoxBlink2 helps 0.7-1.1 despite only 8.8k pairs (many identities, many languages); more share adds nothing;
cleaning neutral. Option `clean_ids` (within-identity median cosine < between-identity p95, arcface_r100 or
wespeaker_r293) is in th.py.

New training ideas (t18, NG base, 5 seeds, seed0=30): base 26.48. EMA 0.995 26.42, batch 1024 26.43,
same-identity random voice re-pairing 0.3 / 0.5: 26.58 / 26.58, lr 5e-4 x30 ep 26.60, lr 3e-4 x30 ep 27.00,
AM-softmax identity loss 0.5: 26.60 (G-Bn -2.0, G-En +2.9), centring on all sources 26.71. All within noise;
vox1test flat (23.3-24.6). Options kept in th.py: `repair_p`, `ema`, `proto_w`, `mu_all`.

Fusion (`tailor/fuse.py`): mean of family means 25.68 vs mean of heads 25.59 (no gain). Adding t17/t18
heads: 25.68 (saturated). `out/subs/s09_broadest.zip` (NG 75 heads, G 54 heads) written for a CodaBench check.

Conclusion: head training and fusion have plateaued (~25.6 estimator, ~22.5 CodaBench). The one clear signal
this round is that more, more diverse identities help (VoxBlink2). Next lever is new data / extraction (B):
more VoxBlink2 identities (the fetch stopped at 1,314 speakers), VGGFace fc7 on VoxCeleb2-dev.

### Removed: nayeem_extval (2026-10-08, user approved)
Earlier external-validation experiment (2026-10-03/04), superseded by this folder. Only .pyc caches, kernel logs
and a pulled public WeSpeaker r293 ONNX were left (source already gone); the folder was never tracked in git.
Its own benchmark (FLAG English + external unseen identities, folds), not comparable to CodaBench:
linear + identity classifier 29.43 +/- 2.3; ridge + identity-classifier fusion 26.84 +/- 1.8;
same + VoxCeleb2 test 26.38 +/- 2.3. Kaggle kernels extval-* and dataset extval-bench still exist.
