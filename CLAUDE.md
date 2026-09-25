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
baseline writes raw L2 distances. Unresolved until the day-1 check: `subs/day1_baseline_asis.zip` (raw
distances) vs `subs/day1_baseline_negated.zip`. Whichever scores about 37 fixes SCORE_SIGN.
- There is ONE constant: `flag.config.SCORE_SIGN` (+1 means submit similarity, -1 means submit negated similarity).
- Internally, every module works with SIMILARITY (higher = same). Only `flag.submit.write_zip` applies SCORE_SIGN.
- Never negate scores anywhere else. Tests must enforce this.

## Submission format
zip containing `no_gender/` and `gender/`, each with `sub_score_v4_English_heard.txt` and
`sub_score_v4_Bangla_unheard.txt`; each line `<pair_id> <score>`; every pair_id of the list exactly once, same order as the list file.

## Rules and ethics (hard constraints)
- Pretrained face/voice encoders are allowed. Every encoder, checkpoint and external dataset MUST be recorded in `docs/declarations.md` the moment it is first used.
- `ALLOW_BENGALI_PRETRAINED = False` (config). Do not use any model whose training data includes Bengali speech (MMS, XLS-R, w2v-BERT 2.0, Whisper encoders, Common Voice Bengali, etc.) until the organisers explicitly allow it.
- No manual labelling or manual inspection-driven decisions on dev/eval samples. Everything touching dev/eval inputs must be fully automatic and identical for every pair.
- Never link dataset subjects to external identity sources. Do not run celebrity recognition, reverse image search, name lookup, or anything that maps a face/voice to a real-world identity.
- Do not redistribute raw data or features publicly. Kaggle datasets holding them stay PRIVATE.
- `TRANSDUCTIVE_TIER_A` (per-list normalisation, AS-norm with unlabelled cohorts, within-modality neighbour smoothing): default False until the organisers answer; code must support both settings.
- `TRANSDUCTIVE_TIER_B` (anything that uses the pair-list co-occurrence structure, e.g. cluster-to-cluster assignment from which faces and voices appear together in trials): FORBIDDEN. Do not implement it. If you notice a change that would make scores depend on which other pairs are in the list beyond Tier A, stop and flag it.
- Never use dev CodaBench feedback to tune more than a handful of high-level switches. Hyperparameters are chosen on local CV.
- `ALLOW_EXTERNAL_DATA = False` (config). USER DECISION 2026-09-26: external datasets (P05: MAV-Celeb v1/v3, VoxCeleb) are FUTURE WORK. Never download, train on, or evaluate with them unless the user explicitly asks in the conversation, even if the organisers allow it. The code stays as is, gated.
- The evaluation plan PDF (5 pages, read in full on 2026-09-26) does NOT answer any of the three email questions (Bengali-pretrained encoders, label-free use of test inputs, external data). Its only system rule is "A pretrained encoder for faces or voices is allowed", plus the mandatory 2-page description and working code link. The email is still needed.

## Engineering invariants
- Python package `flag/` (src layout), configs in `configs/*.yaml`, experiments are `python -m flag.run <config>`.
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

## Project state (updated 2026-09-26; keep this section current, details in docs/log/)

### Built and merged (all stages P00 to P11 have code; 163 tests pass)
| Stage | Module(s) | State |
|---|---|---|
| P00 | `flag.data.index/report/provided`, `flag.metrics`, `flag.submit`, `flag.baseline_fop` | Done. Index 11,349 rows; scorer replica tested against the official formula; day-1 zips built |
| P01 | `flag.validation` (folds, dev-like trial lists, `evaluate`, calibration) | Done. 5 gender-stratified folds x 14 held-out ids, seeds 0-2 in `data/folds.json` |
| P02 | `flag.kaggle.sync/push/pull`, `flag.jobs.smoke` | Done. Private datasets `flag27-code`, `flag27-data`; smoke job passed on 2x T4 |
| P03 | `flag.features.face`, `flag.jobs.extract_faces` | Test run passed; full run `flag27-faces` in progress |
| P04 | `flag.features.voice`, `flag.jobs.extract_voices` | Test run passed; full run `flag27-voices` in progress |
| P05 | `flag.data.external`, `flag.jobs.fetch_mavceleb`, `flag.jobs.fetch_vox2_test` | Future work (user decision); code only, gated by ALLOW_EXTERNAL_DATA; run only on explicit user request |
| P06 | `flag.models` (bank, head, train), `flag.run`, `flag.sweep` | First head trained; 16-config sweep on provided features running |
| P07 | `flag.scoring` (ScoringPipeline, steps, Tier A steps, ablate), `flag.features.voice_attr` | Code + tests; not yet run on real data |
| P08 | `flag.fusion` | Code + tests; not yet run on real systems |
| P09 | `flag.ledger` (add/result/report/plan-day, budget guard, near-duplicate check) | Done; ledger still empty (no uploads yet) |
| P10 | `flag.eval_phase` (schema-checked indexing, frozen manifest, dry run, risk check), `docs/eval_plan.md` | Code + tests; model backend still to add |
| P11 | `paper/`, `flag.paper.tables`, `flag.release_check`, `scripts/reproduce.sh`, `LICENSE` | Skeleton; tables TBD |

### Results so far (local CV EER %, pooled, identity-bootstrap 95% CI; no CodaBench number yet)
| System | Std-En | Gen-En | Notes |
|---|---:|---:|---|
| FOP baseline (organiser recipe, 82 epochs) | 35.61 [32.6, 38.7] | 43.30 [40.3, 46.2] | organiser dev: 32.54 / 32.99 (En) |
| Head, provided VGGFace + ECAPA, CE + MSE 0.5, p_in 0.8, 40 ep (`configs/head_provided.yaml`) | 28.07 [24.2, 31.9] | 36.99 [32.9, 40.8] | run `20260925T205826Z_6f770242`, dev similarities saved |

- Unheard (Bangla) conditions cannot be measured locally until external data (MAV-Celeb v1/v3) is allowed.
- Local Gen-En is much harder than organiser dev Gen-En (43.3 vs 33.0 for FOP): our gender-matched negatives may be harder than theirs. Recheck once dev numbers exist.
- Same-modality train EER: provided VGGFace 8.5%, provided ECAPA 4.85%. Test subset (200 faces / 120 voices): ArcFace r50 and r100 1.9%, WeSpeaker r293 6.3%, r34 6.6%, SpeechBrain ECAPA 6.6%, WavLM-SV 13.4%, ECAPA 6144-d pooled layer 19.9%.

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

### Decisions made along the way
- src layout `src/flag/`; `python -m flag.tasks <target>` mirrors every Makefile target (no make on this Windows box).
- Duplicate check on provided voice features uses cosine >= 0.99, not exact equality (jitter above).
- Local trial lists: positives are the original same-segment (face, voice) rows; voices pooled to a 0.82 unique ratio; positive rate 0.5 (true dev rate unknown).
- Fusion CLI default normalises with fixed statistics from local CV; per-list z-score/rank are Tier A and refuse while the switch is off.
- `per_gender_znorm` defaults to training statistics; list statistics only over all unique faces x unique voices, gated as Tier A. Every scoring step works on the unique-face x unique-voice matrix, and a test proves no step depends on trial pairing (Tier B guard).

### Waiting on the human
1. Upload the two day-1 zips, paste both sets of four EERs, then set `SCORE_SIGN` and record both in the ledger (hypothesis must contain "direction check").
2. Send `flag2027_kit/EMAIL_TO_ORGANIZERS.md`; external data, Tier A and Bengali-pretrained switches depend on the answers.
3. Before the repo goes public (27 Nov): `dataset/meta_file_train_set.csv` and `dataset/drive_link.txt` (teammate commit b904e12) are in git history; publish from a fresh repo or rewrite history. `docs/gpu_budget.csv` and `docs/kaggle_jobs.csv` contain the Kaggle username. `python -m flag.release_check` lists all findings.
4. Licences marked "verify before release" in docs/declarations.md (insightface models, AdaFace, WavLM); ICASSP author kit URL unverified.

### Next steps
1. Pull `flag27-faces` / `flag27-voices` (`python -m flag.kaggle.pull <kernel> --wait`), run `python -m flag.features.check face|voice ...` and publish features with `python -m flag.kaggle.sync features <encoder>`.
2. Build `voice_attr`, rerun the P06 sweep with ArcFace/AdaFace + WeSpeaker/ECAPA blocks and face_attr/voice_attr, then P07 ablations and P08 fusion on the best heads.
3. After SCORE_SIGN is set: first real submission = best local-CV head; log every upload in the ledger.
4. When external data is cleared: MAV-Celeb v1/v3 (unheard proxy + more identities), then VoxCeleb2 test.
5. Before 10 Nov: add a model backend to `flag.eval_phase`, freeze, dry run.
