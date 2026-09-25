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
- The same embedding/file can appear in several lists. Always key by (list, pair_id) and by file path, never by row number.
- Faces are loose 224x224 crops (hair, shoulders, mics), not aligned 112x112.
- Audio: 16 kHz mono, 2 s to 20 s.
- EER is computed per list: only within-list ranking matters. Per-list score transforms are free.

## SCORE DIRECTION (critical)
Organiser docs say higher score = more likely same person. The official scorer code appears to call
roc_curve(gt, -score), i.e. lower = same. Unresolved until the day-1 check (baseline vs negated baseline).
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

## Engineering invariants
- Python package `flag/` (src layout), configs in `configs/*.yaml`, experiments are `python -m flag.run <config>`.
- Features are cached as float16 `.npy` + a parquet index keyed by relative file path, one folder per encoder: `features/<encoder_name>/{index.parquet,emb.npy,meta.json}`. meta.json records checkpoint id, preprocessing, date, code git sha.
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
