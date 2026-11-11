# CLAUDE.md: FLAG 2027 face-voice association

## Mission
Win FLAG 2027 (ICASSP 2027 Grand Challenge). Metric: mean of four EERs
(no_gender/English heard, no_gender/Bangla unheard, gender/English heard, gender/Bangla unheard).
Baseline (FOP): 36.92 dev, 35.32 eval. FAME 2026 winner reached 23.99 on the previous edition.
Read RESEARCH_BRIEF.md before designing anything.

## Task facts (do not re-derive, do not contradict)
- Input: one (face jpg, voice wav) pair; output: a score. Train/dev/eval identities are disjoint.
- Train: 70 English identities, 6,485 positive pairs only, gender CSV provided. No Bengali training data.
- Dev: 30 identities, 4 lists (gender|no_gender x English|Bangla), labels hidden. Eval lists arrive 11 Nov.
- Gender lists: negatives always same gender as the positive.
- The same embedding/file can appear in several lists. Always key by (list, pair_id) and by file content (sha1), never by row number. Dev lists keep separate copies of shared files, so paths differ while sha1 matches.
- Faces are loose 224x224 crops (hair, shoulders, mics), not aligned 112x112. Measured: all 224x224 RGB.
- Audio: 16 kHz mono everywhere (measured). Durations: min 2.0 s, median 4.6 to 5.2 s, 95th percentile under 15.3 s, max 60 s (train), 81.6 s (dev English), 43.9 s (dev Bangla).
- Train reuses audio: 6,485 pairs use 4,029 unique wavs (one speech segment paired with up to 24 frames) and 6,041 unique faces. Train is 40 male / 30 female; samples per identity 2 to 226, median 92.
- Dev list structure (no labels): unique voices / pairs 0.805 to 0.831, unique faces / pairs 0.955 to 0.975, max voice reuse 5 to 8. Files shared by sha1: English gender|no_gender 26 faces, 206 voices; Bangla 74 faces, 273 voices; no_gender English|Bangla 38 faces. No file is shared between train and dev.
- Organiser ECAPA features: the same wav can carry slightly different embeddings in different lists (203 files, cosine >= 0.997, extraction jitter). Faces are bit-identical across copies. `flag.data.provided` checks this.
- Video ids are not recoverable from file names.
- EER is computed per list: only within-list ranking matters. Per-list score transforms are free as far as the metric goes (but see Tier A below for the rules side).

## SCORE DIRECTION (critical)
The evaluation plan PDF (p. 4) says a higher score = more confidence the pair matches. The organisers' scorer
code (`challenge/eval_submission.py`, verified) calls roc_curve(gt, -score), i.e. lower = same, and their
baseline writes raw L2 distances. RESOLVED 2026-09-26 on CodaBench: raw distances (asis) 39.29, negated
60.71, so lower = same and `SCORE_SIGN = -1` (ledger p001/p002). The PDF wording is wrong for the scorer.
- There is ONE constant: `flag.config.SCORE_SIGN` (+1 means submit similarity, -1 means submit negated similarity).
- Internally, every module works with SIMILARITY (higher = same). Only `flag.submit.write_zip` applies SCORE_SIGN.
- Never negate scores anywhere else. Tests must enforce this.

## Submission format
zip containing `no_gender/` and `gender/`, each with `sub_score_v4_English_heard.txt` and
`sub_score_v4_Bangla_unheard.txt`; each line `<pair_id> <score>`; every pair_id of the list exactly once, same order as the list file.

## Rules and ethics (hard constraints)
- Pretrained face/voice encoders are allowed. Every encoder, checkpoint and external dataset MUST be recorded in `docs/declarations.md` the moment it is first used.
- ORGANISER FAQ EMAIL (relayed by the user 2026-10-05; supersedes the earlier oral answer on Bengali data):
  - Test data: no training, adaptation, fine-tuning or ANY supervised/unsupervised processing of test inputs: no clustering,
    test-time adaptation, score normalisation, score calibration, cohort construction, pseudo-labelling, or any parameter,
    statistic, representation or decision rule derived from the test set. => Tier A is FORBIDDEN. Every dev/eval pair is
    scored independently from fixed models and training-only statistics.
  - Bengali speech must not be used to train, fine-tune or adapt an audio encoder. Audio encoders pretrained on VoxCeleb1/2 or
    VoxBlink2 are fine. We treat our voice projection head as audio-side training, so Bengali-LID clips stay dropped.
  - Any face encoder is allowed. Every external dataset, pretrained model and resource must be documented in the system description.
  - Submissions already made with a forbidden setting must be removed from CodaBench (full list after the 2026-10-25 FAQ in `docs/compliance.md`: p003-p012, p022, p023; p001, p002 and p013-p021 comply); REMOVED by the user 2026-10-27).
- `ALLOW_BENGALI_PRETRAINED = False` (config). Do not use any model whose training data includes Bengali speech (MMS, XLS-R, w2v-BERT 2.0, Whisper encoders, Common Voice Bengali, etc.) until the organisers explicitly allow it.
- No manual labelling or manual inspection-driven decisions on dev/eval samples. Everything touching dev/eval inputs must be fully automatic and identical for every pair.
- Never link dataset subjects to external identity sources. Do not run celebrity recognition, reverse image search, name lookup, or anything that maps a face/voice to a real-world identity.
- Do not redistribute raw data or features publicly. Kaggle datasets holding them stay PRIVATE.
- `TRANSDUCTIVE_TIER_A` (per-list normalisation, AS-norm with unlabelled test cohorts, within-modality neighbour smoothing): **FORBIDDEN since 2026-10-05 (organiser FAQ email)**. `flag.config.TRANSDUCTIVE_TIER_A = False`. AS-norm against TRAINING cohorts was allowed by the 2026-10-05 email but is FORBIDDEN by the official Rules & FAQ (relayed 2026-10-25): no Z/T/S-norm, AS-norm, CSLS or other cohort normalisation or calibration of scores, even with training-only cohorts (`tv1.score.Scorer` refuses `score.asnorm`). The FAQ also allows: frozen age/gender models, encoders pretrained on Common Voice/VoxBlink2 etc., a fixed gender-consistency term in no_gender scores, leaderboard use for selection among our own candidate systems (not for parameters). Audit of p023 and the list of non-compliant CodaBench submissions: `docs/compliance.md`; FAQ text: `docs/organiser_faq_2026-10.md`.
- `TRANSDUCTIVE_TIER_B` (anything that uses the pair-list co-occurrence structure, e.g. cluster-to-cluster assignment from which faces and voices appear together in trials): FORBIDDEN. Do not implement it. If you notice a change that would make scores depend on which other pairs are in the list beyond Tier A, stop and flag it.
- Never use dev CodaBench feedback to tune more than a handful of high-level switches. Hyperparameters are chosen on local CV.
- `ALLOW_EXTERNAL_DATA = True` since 2026-09-26 by USER DECISION ("do whatever it takes", then "use it now"): MAV-Celeb v1 (English-Urdu) and v3 (English-German) from the organisers' own Drive, train splits only (their test labels are hidden). VoxCeleb2 (HF ProgramComputer/voxceleb, CC-BY-4.0) also allowed since 2026-09-26 by USER DECISION ("go ahead more aggressively to beat 19.13"); Bengali-LID clips are dropped. Every external source goes into docs/declarations.md. 2026-10-05: the organisers allowed the external data (relayed by the user), so no no-external-data fallback is needed.
- The evaluation plan PDF (5 pages, read in full on 2026-09-26) does NOT answer any of the three email questions (Bengali-pretrained encoders, label-free use of test inputs, external data). Its only system rule is "A pretrained encoder for faces or voices is allowed", plus the mandatory 2-page description and working code link. The email is still needed.

## Engineering invariants
- Python packages: `flag/` in `src/flag/` (library: data, metrics, models, scoring, submit) and `tailor/` in `tailor_v0/tailor/` (embedding extraction); pyproject `where = ["src", "tailor_v0"]`, configs in `configs/*.yaml`, experiments are `python -m flag.run <config>`.
- Features are cached as float16 `.npy` + a parquet index, one row per unique file content (sha1, representative path, emb_row), one folder per encoder: `features/<encoder_name>/{index.parquet,emb.npy,meta.json}` (voice encoders also `windows.npy` + `windows.parquet`). meta.json records checkpoint id, preprocessing, date, code git sha. Look up by sha1 (`flag.features.cache.lookup`, `flag.models.bank.block`).
- Every experiment writes `runs/<timestamp>_<confighash>/` with config, git sha, local CV table (4 EERs + overall + bootstrap 95% CI), and dev predictions.
- Seeds fixed; deterministic where possible.
- Unit tests (`pytest`) for: index parsing, scorer replica vs sklearn reference, submission writer (order, completeness, NaN, sign), feature/index alignment.
- Compute: Kaggle T4 x2 / P100, 16 GB VRAM, ~12 h sessions, ~30 GPU-h/week, ~20 GB disk. Heavy extraction runs on Kaggle via `flag/kaggle/` tooling; head training and scoring must run on CPU in minutes.
- Model weights only from HF Hub, Kaggle Models, GitHub releases, or pip. Pin versions in `requirements-kaggle.txt`.
- The human uploads to CodaBench. You prepare zips and ledger entries; you never claim a leaderboard number you did not see in the ledger.

## Working style
- Before each stage: restate the goal, list files you will touch, list risks. Then implement in small commits.
- Prefer boring, well-tested code over clever code. No notebooks as source of truth; notebooks only as thin Kaggle launchers.
- When a claim about a model/dataset is uncertain (checkpoint URL, training data languages, licence), verify it (read the model card / repo) and cite the URL in declarations.md; if you cannot verify, say "unverified" and ask.
- Writing in docs and the paper: plain, specific, no em-dashes, no hype words.

- USER DECISION 2026-10-25: NO score term may depend on the list LANGUAGE (p022/p023 used `age_agree.langs: [English]`;
  it reads test-list information = possible "test-specific decision rule"). Every term must be the same on English and
  Bangla lists; only the gender/no_gender track may switch a term. Guards: `tv1.score.Scorer`, `tv2.system.frozen_scorer`
  (`TV_LEGACY_SCORING=1` only to reproduce p022/p023). Compliant replacement: p024 (`tailor_v2/SYSTEMS.md`).

## tailor_v6 (2026-10-25, `tailor_v6/PLAN.md`, `NOTES.md`; USER: "Do 1 & 3 then 4")
- E1 language-blind age cues: negative. E3 +9,901 non-South-Asian VoxBlink2 speakers (snapshot s3 = 51,166 voice /
  51,444 face rows): CV -0.3, estimator tie, no winner. E4 (paper): what encoders know beyond gender and age
  (matched-negative EER per encoder). p024 stays the system to upload; it retrains exactly (`tailor_v6/sweeps/f_e.sh`).
- `rows_snapshot` counts are DE-DUPLICATED rows_table rows (`tailor_v4/snapshot.py` prints them since 2026-10-25;
  it printed item counts before); `tv2.system.snapshot` refuses a limit above the rows present; `tv2.family` uses
  the members' snapshot. Never train while a fetch round could be finalised unless the snapshot is exact.

## Current focus (2026-10-13): tailor_v5 CLOSED (`tailor_v5/PLAN.md`, `NOTES.md` closing summary); next version not started
- tailor_v5 so far (all in `tailor_v5/NOTES.md`): A data attribution (leave-one-group-out, savb scaling, region test:
  region matters within VoxCeleb2, not within VoxBlink2; dropping MAV v3 helps); B1 voice language-shift NAP and B2
  cross-modal cohort AS-norm negative; B5 VoxBlink2 WeSpeaker encoder (vb2_samr100ft) -> p021; B4 attribute analysis
  (gender+age alone EST 34.55 < FOP baseline; the system's EER on attribute-matched negatives is ~31 vs ~14; the age cue
  helps English and hurts Bangla) -> p022. Sweeps run detached via `tailor_v5/queue.sh`; logs `tailor_v5/runs/*.out`.
  The VoxBlink2 fetch (`tailor_v0/youtube_supervisor.sh`) runs again since 2026-10-13 22:23 (USER: resume; it had
  stopped with a WSL restart). It embeds on the GPU after every round: do not start GPU sweeps next to that phase.
- tailor_v5 D (2026-10-13, USER REQUEST: 10-20 fusion/loss techniques on the best recipe; NOTES D, `analysis/d_study.md`):
  27 variants, pre-registered selection; only the SigLIP sigmoid loss wins on CV and estimator; fusion architectures do
  not help -> p023. LESSON: run head sweeps with ONE GPU worker (two side by side are 5-20x slower each under WSL).
  The PC is shared now: run GPU work only when the user says start.
- **BEST real CodaBench (compliant): p032 = 15.74** (2026-11-08; ng_en 12.50, ng_bn 12.52, g_en 17.92, g_bn 20.03; frozen system `p032_fam8_pg_s6_flip_conf` (was cand_p031_conf) = p031 members and face flip + age cue weighted per pair by voice-age confidence 1/(1+(sv/8)^2), sv = std of the 3 voice-age estimates; NEW dev estimator 15.91 (predicted gain 0.27, real 0.23); `subs/tailor_v11_p031_conf_full.zip`; `tailor_v2/SYSTEMS.md`, `tailor_v11/NOTES.md` step A). New reference: p032 = holdout CV 15.21 / new dev estimator full 15.91 / CodaBench 15.74.
- tailor_v13 EVAL PHASE 2026-11-11 (`tailor_v13/NOTES.md`): eval lists in `tailor_data/raw/challenge/data/eval_set/` (raw) and `eval_lists/` (gender/English_valid.txt face-path fix), source `lists_eval`, 2,326 pairs, ~10 identities; all embeddings extracted. Eval estimator `ground_truth_v0/eval/` (distance thresholds 0.60/0.65, analysis only; `python ground_truth_v0/eval/evaluate_submission.py <zip>`, report as "eval estimator, not CodaBench"). p032 eval est 22.44 (best submitted system; ranking transfers, Spearman 0.87; per-cell ranks do not). Upload zips `subs/eval/p032_fam8_pg_s6_flip_conf.zip` (A), `subs/eval/p031_fam8_pg_s6_flip.zip` (B), pre-registered. USER 2026-11-11: this repo is never submitted; commit freely.
- tailor_v12 DONE 2026-11-11 (`tailor_v12/PLAN.md`, `NOTES.md`), all negative, p032 stays: 1 age cue as fitted LLR (16.76), 2 recording-condition gate FAIL, 3 audeering emotion voice block `audemo_l6` (pass vgen7, all sources extracted) FAIL, 4 5-fold over all 70 FLAG ids (`tv1.split.holdout_ids(seed, fold)`, `split_fold` in tv2.run) NOT adopted: agrees with dev on 0 of 4 composition changes, so FLAG-domain CV cannot judge member choices; the dev estimator stays the judge.
- Previous best: p031 = 15.97 (2026-11-03; ng_en 12.30, ng_bn 12.94, g_en 17.92, g_bn 20.71; p030 + face flip averaging at scoring time (same models; each face block L2(L2(e(x)) + L2(e(flip x)))); NEW dev estimator 16.18 (predicted gain 0.23, real 0.25); `subs/tailor_v10_fam8_pg_s6_flip_full.zip`; frozen 2026-11-03 as `p031_fam8_pg_s6_flip` (`tv2.system freeze --face-flip`, `tv2/flip.py`; eval lists: `tv2.evallists extract NAME --system p031_fam8_pg_s6_flip`); `tailor_v2/SYSTEMS.md`).
  Reference for the next phases: p031 = holdout CV 15.16 / new dev estimator full 16.18 / CodaBench 15.97. tailor_v11 DONE 2026-11-03 (`tailor_v11/PLAN.md`, `NOTES.md`; USER: no new giant encoder for now): steps A, C, E, F negative (E: zoom views CV -0.4 but estimator +0.14); only post-hoc upload candidate `cand_p031_conf` (estimator 15.91). Step B (USER "Start B", OpenCLIP bigG LAION-2B, fgen7) NEGATIVE 2026-11-04 (estimator +0.45 added, +0.81 replacing MetaCLIP2-G); D not started.
- Previous best: p030 = 16.22 (2026-11-03; ng_en 12.70, ng_bn 13.23, g_en 18.13, g_bn 20.84; `p030_fam8_pg_s6` = p029 without the 8 e_s2 member runs (p024 face set): 4 kinds x {g_peg, g_pemg} x 6 seeds = 48 heads, p029 scoring; holdout CV 15.17, NEW dev estimator 16.41 (predicted gain 0.19, real 0.14); `subs/tailor_v10_fam8_pg_s6_full.zip`; not archived; `tailor_v10/NOTES.md`, `tailor_v2/SYSTEMS.md`).
- Previous best: p029 = 16.36 (2026-11-03; ng_en 12.70, ng_bn 13.23, g_en 18.53, g_bn 20.98; `p029_fam12_pemg_s6`: p027 with the MetaCLIP2-H members replaced by MetaCLIP2-G (`metaclip2_g14`, pass fgen5), 24 member runs, p027 scoring; holdout CV 15.09, NEW dev estimator 16.60 (predicted gain 0.35 = real), old estimator 20.21; `subs/tailor_v10_fam12_pemg_s6_full.zip`; archived on E: 2026-11-03 by user request (sha256 f2031a0c..., `tailor_v2/SYSTEMS.md`); `tailor_v10/NOTES.md`, `tailor_v2/SYSTEMS.md`).
  p028 = 16.53 (2026-11-03; 12.70 / 13.37 / 18.53 / 21.53): p027 members + confidence-weighted age cue (`p028_fam12_g09_s6_agecon`; new estimator 16.70, predicted gain 0.25, real 0.18).
  Old reference (superseded by p030): p029 = holdout CV 15.09 / new dev estimator full 16.60 / CodaBench 16.36 (same bar: >= 0.2 replacement, 0.1-0.2 candidate, 6 seeds).
- Previous best: p027 = 16.71 (2026-10-31; ng_en 12.70, ng_bn 13.66, g_en 18.94, g_bn 21.53; `p027_fam12_g09_s6`: p026's member configs + their PE-Core L + MetaCLIP2 twins (g_pemc), 6 seeds each = 24 runs, `gender_agree.w` 0.09 on no_gender lists (was 0.03) as system score_override; holdout CV 15.22, NEW dev estimator 16.95 (predicted gain 0.11 = real), old estimator 20.66; `subs/tailor_v9_fam12_g09_s6_full.zip`; not archived: gain 0.11; `tailor_v9/NOTES.md` steps 4-7, `tailor_v2/SYSTEMS.md`).
  Proposed reference for the next phases (the user set p026 on 2026-10-30): p027 = holdout CV 15.22 / new dev estimator full 16.95 / CodaBench 16.71. Selection bar on the new estimator (USER 2026-10-31): gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload candidate; seed noise is 0.1-0.2, so compare families with 6 seeds.
- Previous best: p026 = 16.82 (2026-10-30; ng_en 13.29, ng_bn 13.80, g_en 18.94, g_bn 21.25; `p026_fam8_peg`, p024 members + their PE-Core G/14 twins (`pe_core_g14`, pass fgen4), 8-member mean, holdout CV 15.30, estimator 20.61, `subs/tailor_v8_fam8_peg_full.zip`; not archived: gain 0.13).
  **REFERENCE FOR THE NEXT PHASES (USER 2026-10-30): p026** = holdout CV 15.30 / full estimator 20.61 / CodaBench 16.82. A new system replaces it only if CV and estimator are both better with an estimator gap > 0.35; both better by less = upload candidate. One-head probes still compare with their own ref (15.94 / 21.50). tailor_v6-v8 notes: `tailor_v7/NOTES.md`, `tailor_v8/NOTES.md`.
- tailor_v9 (2026-10-30/31, `tailor_v9/NOTES.md`): training-data selection, all NEGATIVE or ties, p026 stays. Step 1 noise filters on
  external rows (`train.drop`, audit + filters, teacher small-loss T): all inside the noise floor (0.20 CV / 0.40 EST on one head).
  Step 2 FLAG-like identity subsets (logistic FLAG vs external): worse. Step 3 ECAPA2 voice encoder (pass vgen6): fam8_ec CV 15.16 /
  full EST 20.69, a tie. Voice encoders look saturated (ReDimNet v1/v2, ECAPA2); all local South Asian VoxBlink2 speakers are in s2.
- Previous best: p025 = 16.95 (2026-10-27; ng_en 13.69, ng_bn 13.37, g_en 18.94, g_bn 21.80; `p025_fam8_pe_mix`, p024 members + their PE-Core L twins, CV 15.44, estimator 20.80, `subs/tailor_v7_fam8_pe_mix_full.zip`).
- Previous best COMPLIANT: p024 = 17.25 (2026-10-27; ng_en 13.69, ng_bn 14.08, g_en 19.14, g_bn 22.07; `p024_fam6_d1_siglip_full_ageall`, p023 models with the age cue on all lists, CV 15.64, estimator 21.00, `subs/tailor_v5_fam6_d1_siglip_full_ageall.zip`; archived on E: by USER REQUEST). Before it: p021 = 17.69. Best real CodaBench overall: p023 = 17.14 (uses the forbidden language switch) (ng_en 13.69, ng_bn 14.08, g_en 19.14, g_bn 21.66; = p022 recipe with the SigLIP
  loss; system `p023_fam6_d1_siglip_full`, `subs/tailor_v5_fam6_d1_siglip_full.zip`, estimator 20.38, holdout CV 15.64).
  p022 = 17.42 (ng_en 13.69, ng_bn 13.94, g_en 19.96, g_bn 22.07; = p021 with the age cue
  only on English lists, `score_override` in system.json; estimator 20.65). p021 = 17.69 (ng_en 13.69, ng_bn 14.22, g_en 19.96, g_bn 22.89; tailor_v5
  `fam6_add100ft_full`: no MAV v3 + vb2_samr100ft voice encoder; estimator 21.21; a tie with p020). p020 = 17.83 (ng_en 14.09, ng_bn 14.51, g_en 19.96, g_bn 22.75; tailor_v4, 6,190 South Asian
  VoxBlink2 speakers; a tie with p019). p019 = 17.90 (ng_en 14.09, ng_bn 15.22, g_en 19.14, g_bn 23.16; system `p019_fam6_s1sp50_full`,
  `subs/tailor_v3_fam6_s1sp50_full.zip`, estimator 21.39, holdout CV 16.69). p017 = 18.63 (estimator 22.24),
  p016 = 19.90 (estimator 23.23); p018 (estimator 21.71) not on CodaBench. Estimator vs CodaBench now -3.2 to -3.6.
- Lever: South Asian training identities (region test: CV -1.2 vs random ids of the same count), as their own batch
  groups: `sa` = 455 VoxCeleb2 dev ids, `savb` = South Asian VoxBlink2 speakers (a merged group dilutes the VoxCeleb2
  ids and is worse), two-phase sampling (last 15% of steps region-heavy). The VoxBlink2 fetch takes South Asian
  language folders first (`--first-langs`), Bengali excluded.
- tailor_v4 (USER DECISION 2026-10-09): retrain only once the fetch has a very good amount of South Asian VoxBlink2
  speakers (proposed trigger 4,000+ embedded; status `python tailor_v4/snapshot.py`). Until then no retrains on new rows.
- Encoder fine-tuning is closed (CLIP-L, r34, FaceNet: no held-out gain). Head settings, cue weights and new encoder
  heads are saturated (tailor_v3 night 1). Eval path verified: `tv2/evallists.py` (dev dry run reproduces p016), see
  `tailor_v2/SYSTEMS.md` (how every system was made, exact rescore, scoring of NEW test data; USER REQUEST 2026-10-08:
  reproducibility, never lose the models).
- RULE: every system that goes to CodaBench is frozen with `python -m tv2.system freeze` (+ `verify`) and documented in
  `tailor_v2/SYSTEMS.md`. USER DECISION 2026-10-11: the E: password-zip ARCHIVE is only for a huge result, i.e. a
  CodaBench gain of at least 1-2 points over the best, confirmed by the user (p020 17.83 was archived anyway on 2026-10-12 because the user asked to keep it). Run dirs (`tailor_v2/runs`) are git-ignored. Copies (USER DECISION 2026-10-09: others can
  reach E:): the plain system stays LOCAL only (`tailor_data/systems/<name>/`, read-only); E: gets only an AES-256
  password zip `E:\FLAG27_archive\systems\<name>.zip` (Windows 7-Zip: `7z a -tzip -mem=AES256 -p<password>`; test
  it, compare sha256 after the copy). The password is the user's; never write it into any file, doc or memory.
- Training rows grow with the VoxBlink2 fetch: scoring statistics are frozen per system; retraining a past system uses
  `rows_snapshot` (tv2.run). Estimator vs CodaBench is now -3.3 to -3.8 (p014-p016), ranking correct.
- `tailor_v1/` CLOSED (`tailor_v1/README.md`). Best real CodaBench: p013 = 23.16 (ng_en 20.04, ng_bn 17.92, g_en 26.07,
  g_bn 28.61; `subs/tailor_v1_e3_clip_fc7.zip`, committed by USER DECISION).
- `nayeem_v1/` (USER DECISION 2026-10-07): teammate's sub20 push imported from `nayeem_sub20_transfer_2026-10-08.zip` as an
  experiment direction (best CodaBench s08 = 22.47, 116 MLP heads, Kaggle-trained, dev scores only, no weights). Study:
  `tailor_v2/STUDY_nayeem_v1.md`. Never run its `final.py`, `run.py --eval`, `tailor/evalpull.py` or `lib.score_gt`
  (they read the estimator's label file). No Kaggle: train locally.
- Candidate `subs/fuse_nayeem_s08_tailor_p013_w05.zip` (estimator 24.75) is dev-only (s08 cannot score eval lists).

## ground-v0 (branch `ground-v0`, USER 2026-10-31): new local dev estimator
- `ground_truth_v0/new/` (labels m3_k50, README, meta.json, backtest.csv): dev pseudo ground truth from clustering the
  dev faces and voices and linking clusters through trial co-occurrence (`ground_v0/`, notes `ground_v0/NOTES.md`).
  Back-test vs 13 real CodaBench results: MAE 0.29, Spearman 0.995 (old `ground_truth_estimator/`: 3.49, 0.956).
  Use: `python ground_truth_v0/new/evaluate_submission.py <zip>` (CodaBench format); report as "estimator, not
  CodaBench"; gaps under ~0.5 are ties (~1% label error).
- Local research only, isolated from the main path (`tests/test_ground_v0.py`). Agreed limits: no CodaBench probe zips,
  no real-identity lookups, never the celebrity-name columns; `ground_truth_v0/old/` (user-supplied, identity names) is
  git-ignored. Eval-phase use: the user decides after a rules check.

## Embeddings (done 2026-10-05)
- ALL embeddings are extracted (`tailor_data/features/`, 16 sources, 6 face + 5 voice encoders + attributes). Recipes,
  columns and loading code: `tailor_v0/README.md`; a transferable bundle `flag27_embeddings_tailor_v0.zip` has its own README.
- Raw media (`tailor_data/raw/`, 306 GB) and the code in `tailor_v0/` are KEPT on purpose, to re-download, re-extract or
  re-embed any part found faulty. Never delete them.
- 2026-10-07 (USER DECISION, C: was full and crashed WSL twice): raw media moved to `E:\FLAG27_archive\raw` (= /mnt/e/...;
  verified by file lists, sizes and SHA-1 samples). `tailor_data/raw/{vox1,nym_aug,youtube,mavceleb}` are symlinks to it;
  `challenge` stays local. 2026-10-08 (USER DECISION): the local `tailor_data/raw/vox2` copy (257 GB, 8 zips + meta,
  same sizes as on E:, re-downloadable from HF ProgramComputer/voxceleb) was deleted; `raw/vox2` is now a symlink to E: too. The E: folder is protected:
  files read-only, Windows ACL denies delete/rename for Everyone (undo only with user approval:
  `icacls E:\FLAG27_archive /remove:d *S-1-1-0`). Its README says only "Research data. Do not delete". WSL disk compacted
  2026-10-07 (vhdx 544 -> 422 GB, C: 4 -> 129 GB free): run `sudo fstrim -av` + diskpart `compact vdisk` again if C: fills.
  2026-10-08: the archive is read-only, so the growing VoxBlink2 fetch moved to a local copy: `tailor_data/raw/youtube` ->
  `youtube_local/` (voxblink2 copied from E: and verified by full diff; `_meta`, `_old`, `vox1test` are symlinks to E:).
  The E: copy of voxblink2 is the 2026-10-08 snapshot and stays untouched.
- Raw data, embeddings and archives never go into git (`.gitignore` covers `/tailor_data/` and data extensions anywhere).
- Work on branch `tailor/embeddings-v0`, not `main`.
- Wespeaker dev embeddings checked 2026-10-05 (nym's no_gender dev wespeaker had been faulty): ours are clean (no NaN/zero/duplicates,
  emb == mean of windows, agreement with ecapa_sb/ecapa_org consistent across all four dev lists).
- `ground_truth_estimator/` (teammate's tool, untracked, USER DECISION 2026-10-05): a black-box scorer that returns the 4 EERs + overall
  for a submission zip (about 9% on the CodaBench 9.07 purified submission; deviation roughly -1.5 to +2 points vs CodaBench).
  Allowed use: ONLY `python ground_truth_estimator/evaluate_submission.py <zip|dir>` to read the printed EER table.
  Rules:
  - Never open, print, grep, load, summarise or copy from `ground_truth_labels.csv/json` or the code's label tables, and never use
    the `celebrity_name`/`face_id` columns for anything. Do not train, calibrate, pseudo-label or select pairs with them.
  - USER DECISION 2026-10-05 (supersedes "hyperparameters on local CV only" and "a handful of switches"): use the estimator as
    much as useful, on every candidate. Always report local CV AND estimator side by side; the user weighs the estimator more
    (CV can miss domain shift). Deviation is -1.5 to +2 vs CodaBench, so gaps under ~2 points are ties. Data point 2026-10-07:
    p013 estimator 25.75 vs CodaBench 23.16 (-2.6; per cell ng_en -4.8, ng_bn -1.9, g_en -3.5, g_bn -0.3): on our systems
    the estimator is pessimistic, most on English lists. Use it for ranking, not as a CodaBench prediction. Prefer configs that
    win on both (dev and eval identities differ, so pure dev selection can overfit). Always pass `--polarity distance`.
  - Log each estimator number in `docs/RESULTS.md` marked "estimator, not CodaBench"; never call it a leaderboard number.
  - It is committed to this private working repo (user decision 2026-10-05; this repo is NOT the one submitted to the organisers). Before any
    public or organiser-facing repo is made, leave `ground_truth_estimator/` out of it, and never mention it in the paper or code release.
  - Open risk, flagged to the user: the labels were built from real-world identities of dev subjects. If the organisers object, stop
    using it and fall back to local CV + CodaBench.

## Project state (snapshot of 2026-09-26, Kaggle era; the 'Current focus' above is newer; details in docs/log/)
- (REMOVED 2026-10-05, `flag.estimator` and the `skt_v*`/`nayeem_*` zips it read are gone) old pseudo-label dev estimator:
  - Pseudo-labels come from p006: the top 50% of pairs in each list.
  - The proxy is mapped to real dev EER per cell. Leave-one-out error is 1-4 points; Spearman 0.80.
  - It cannot rank anything above p006 (p006 is its floor). Use it only for choosing what to submit and for sanity checks, never for hyperparameters.
  - Add each new real CodaBench result to `KNOWN`.

### Built and merged (all stages P00 to P11 have code; 179 tests pass)
| Stage | Module(s) | State |
|---|---|---|
| P00 | `flag.data.index/report/provided`, `flag.metrics`, `flag.submit`, `flag.baseline_fop` | Done. Index 11,349 rows; scorer replica tested against the official formula; day-1 zips built |
| P01 | `flag.validation` (folds, dev-like trial lists, `evaluate`, calibration) | Done. 5 gender-stratified folds x 14 held-out ids, seeds 0-2 in `data/folds.json` |
| P02 | `flag.kaggle.sync/push/pull`, `flag.jobs.smoke` | Done. Private datasets `flag27-code`, `flag27-data`; smoke job passed on 2x T4 |
| P03 | `flag.features.face`, `flag.jobs.extract_faces` | Done: 10,485 faces, 0.1-0.6% detection fallback |
| P04 | `flag.features.voice`, `flag.jobs.extract_voices` | Done: 7,541 voices + degraded train copies |
| P05 | `flag.data.external`, `flag.jobs.fetch_mavceleb`, `flag.jobs.fetch_vox2_test` | Future work (user decision); code only, gated by ALLOW_EXTERNAL_DATA; run only on explicit user request |
| P06 | `flag.models`, `flag.run`, `flag.sweep`, `flag.compose`, `flag.jobs.run_head` | 5 batches on Kaggle CPU; best composite overall 31.62 |
| P07 | `flag.scoring` (ScoringPipeline, steps, Tier A steps, ablate), `flag.features.voice_attr` | Code + tests; not yet run on real data |
| P08 | `flag.fusion` | Code + tests; not yet run on real systems |
| P09 | `flag.ledger` (add/result/report/plan-day, budget guard, near-duplicate check) | Done; ledger still empty (no uploads yet) |
| P10 | `flag.eval_phase` (schema-checked indexing, frozen manifest, dry run, risk check), `docs/eval_plan.md` | Code + tests; model backend still to add |
| P11 | `paper/`, `flag.paper.tables`, `flag.release_check`, `scripts/reproduce.sh`, `LICENSE` | Skeleton; tables TBD |

### Validation protocol v2 (USER REQUEST 2026-09-26: validate on unseen + unheard, keep a small seen part)
- 5 identity-disjoint gender-stratified folds; configs pool 3 fold seeds (`run.fold_seeds: [0,1,2]`), bootstrap resamples speakers.
- Std/Gen-En = unseen + heard. Std/Gen-Shift = same trials with degraded voices (telephone/codec/noise/reverb, `<encoder>__shift` caches from `extract_voices --degrade`): unseen + recording-shift PROXY for unheard (shift doubles voice-voice EER 4.0 -> 9.1). Std-Seen = ~10% held-out segments of training ids (memorisation check). True unheard (Bengali) exists only on CodaBench; external data is future work.
- `overall` = mean(Std-En, Gen-En, unheard stand-in pair). Shift columns need our own voice encoders (organiser ECAPA cannot be re-extracted on degraded audio).
- Every run is logged in `docs/RESULTS.md` (time, name, method, result, comment); `flag.run`, `flag.compose`, ablations and `kaggle.pull` add rows automatically.

### Results so far (EER %, local CV; full history in docs/RESULTS.md; no CodaBench number yet)
| System | Std-En | Gen-En | Std-Shift | Gen-Shift | Seen | overall |
|---|---:|---:|---:|---:|---:|---:|
| FOP baseline (v1 protocol) | 35.61 | 43.30 | n/a | n/a | n/a | ~39.5 heard |
| VGGFace + provided ECAPA, MLP (b1) | 28.95 | 37.18 | n/a | n/a | 1.56 | 33.06 heard |
| VGGFace + WeSpeaker r293, linear head (b2, `configs/p2b2/vgg_w293_linear.yaml`) | 25.86 | 37.22 | 28.93 | 38.87 | 2.82 | 32.72 |
| same + gender adversary (b3, `configs/p2b3/lin_adv.yaml`) | 32.59 | 34.22 | 36.40 | 37.46 | 2.14 | 35.17 |
| Per-track composite v1 (std <- linear, gen <- linear+adversary 0.5) | 25.86 | 34.22 | 28.93 | 37.46 | 2.82 | 31.62 |
| **Per-track composite v2** (std <- linear scored cosine > AS-norm > mismatch penalty, gen <- linear+adversary 0.3; run `20260926T032134Z_compose`, zip `subs/p003_composite_31.26.zip`) | **25.31** | **34.36** | **28.32** | **37.05** | 2.25 | **31.26** |

Lessons:
- Huge seen/unseen gap (seen 1-3% vs unseen 26-37%): heads memorise the ~56 training ids; generalisation is the bottleneck. Dropout/weight decay lower memorisation but do not improve unseen EER.
- Stronger face-ID encoders (ArcFace/AdaFace, 2% face-face EER) are WORSE for cross-modal matching than VGGFace fc7 (38.3 vs 30.4 Std-En); stacking extra face or voice encoders also hurts.
- WeSpeaker r293 is the best voice encoder (3.3% voice-voice; Std-En 28.95 -> 25.86 vs provided ECAPA).
- Gender trade-off: a gender adversary helps gender lists (Gen-En 34.2) but costs ~7 points on standard lists -> use a different system per track (track = list metadata).
- Scoring (fold seed 0, linear head): cosine 33.52 -> AS-norm train cohort 32.52 -> + gender-mismatch penalty 32.41 -> + gender-direction removal on gender lists only 32.05. Same-gender batches hurt.
- Per-track fusion (P08, batch 6) of three heads per track gives nothing (std 26.79 vs 26.82 single, gen 35.67 vs 35.71): the heads are too correlated. Tuning of both sides has plateaued.
- Run-to-run noise ~2 points (same config 28.07 local vs 30.39 Kaggle); CIs ~±2.5. Compare only with pooled fold seeds.
- Local Gen-En (FOP 43.3) is much harder than organiser dev Gen-En (33.0); recheck once dev numbers exist.

### Tried, failed, fixed (do not repeat)
- onnxruntime-gpu 1.27+ is built for CUDA 13; the Kaggle image is CUDA 12.8, so ORT silently fell back to CPU. Pinned `onnxruntime-gpu==1.26.0`; `flag.features.gpu.check_session` now raises if a session is not on CUDA while a GPU exists. A smoke test must check a real session's providers, not `get_available_providers()`.
- insightface 0.7.3 `Attribute` (genderage) has no `swapRB` attribute; use swapRB=True as its own `get` does.
- AdaFace (CVLFace code) imports `fvcore`; added to requirements-kaggle.txt. Loaded without transformers remote code (fragile with transformers 5.0).
- torchaudio has no CPU wheel for local torch 2.13; voice front ends are tested on Kaggle with `--limit` runs.
- Local CPU is slow (about 18 GFLOP/s per thread): one head fit is about 2 min, a 5-fold CV about 12 min with 5 workers; FOP 5-fold CV about 8 min.
- Kaggle CLI output crashed on the Windows console (cp1252): `flag.kaggle.common.kaggle` forces UTF-8.
- The first data upload failed because the challenge zips were removed from the repo root; data now lives only in `dataset/` (same folder as `Dataset/` on Windows). `flag.kaggle.sync data` stages the extracted folders.
- A plugin hook blocks any Bash command whose text looks like a git hook bypass flag, even inside a heredoc; use the file tools for such edits.
- Subagents in worktrees must run tests with `PYTHONPATH=src` because the editable install points at the main repo. Four parallel subagents (P07-P11) hit an auth error once and were resumed from their transcripts.
- The laptop has 7.4 GB RAM: the OS killed local CV runs twice. ALL training and sweeps run on Kaggle CPU sessions (`flag.jobs.run_head`, ~30 GB RAM, no GPU quota); outputs come back via `flag.kaggle.pull`.
- The Kaggle launcher must not call nvidia-smi unconditionally (absent on CPU sessions).
- Voice extraction OOM on T4 at clip 4000: an 80 s clip = ~53 windows in one ResNet-293 batch. Windows are chunked (16) and the ORT arena is capped (6 GB).
- Outputs of an ERRORED kernel are not attached as kernel sources; resume from a dataset instead (`flag.kaggle.sync resume`, `push --resume-from dataset:<name>`). Still open: the dataset resume reported `resumed: 0` (parts not found); investigate before relying on it.

### Decisions made along the way
- package folder `src/flag/` (2026-10-05: old `skt/`, `nayeem*/`, `nym*/`, `skt_v*/`, `dev_estimated_ground_truth*`, `archive/`, `scratch/` removed; they stay in git history); `python -m flag.tasks <target>` mirrors every Makefile target (no make on this Windows box).
- Duplicate check on provided voice features uses cosine >= 0.99, not exact equality (jitter above).
- Local trial lists: positives are the original same-segment (face, voice) rows; voices pooled to a 0.82 unique ratio; positive rate 0.5 (true dev rate unknown).
- Fusion CLI default normalises with fixed statistics from local CV; per-list z-score/rank are Tier A and refuse while the switch is off.
- `per_gender_znorm` defaults to training statistics; list statistics only over all unique faces x unique voices, gated as Tier A. Every scoring step works on the unique-face x unique-voice matrix, and a test proves no step depends on trial pairing (Tier B guard).

### Waiting on the human
1. Upload the two day-1 zips, paste both sets of four EERs, then set `SCORE_SIGN` and record both in the ledger (hypothesis must contain "direction check").
2. Send `flag2027_kit/EMAIL_TO_ORGANIZERS.md`; external data, Tier A and Bengali-pretrained switches depend on the answers.
3. Before the repo goes public (27 Nov): `dataset/meta_file_train_set.csv` and `dataset/drive_link.txt` (teammate commit b904e12) are in git history; publish from a fresh repo or rewrite history. `docs/gpu_budget.csv` and `docs/kaggle_jobs.csv` contain the Kaggle username. `python -m flag.release_check` lists all findings.
4. Licences marked "verify before release" in docs/declarations.md (insightface models, AdaFace, WavLM); ICASSP author kit URL unverified.

### Next steps (rewritten 2026-10-05)
1. Train heads on the tailor embeddings (`tailor_data/features/`, see `tailor_v0/README.md`): re-test which face/voice encoder pairs work
   (the Kaggle-era lessons above used vggface_fc7 + wespeaker_r293 on 70 ids; external identities from MAV-Celeb/VoxCeleb2 are now available).
   Features per source are read by sha1 (`flag.features.cache`); training runs on CPU or the local RTX 4070.
2. Score with `ground_truth_estimator/evaluate_submission.py` (rules in "Current focus"); real CodaBench uploads stay the human's job.
3. Before 10 Nov: add a model backend to `flag.eval_phase`, freeze, dry run. No Tier A anywhere (forbidden).
4. Old Kaggle-era material kept for reference only: `configs/p2*`, `docs/RESULTS.md`, `docs/log`, `ledger.csv` (real CodaBench results).
