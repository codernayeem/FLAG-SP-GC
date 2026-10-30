# Compliance audit against the FLAG 2027 Rules & FAQ

The organisers' FAQ was relayed by the user on 2026-10-25. It replaces the FAQ email of 2026-10-05 (CLAUDE.md "Rules and ethics").
Audit date 2026-10-25, system p023 (`tailor_data/systems/p023_fam6_d1_siglip_full`, CodaBench 17.14); everything below also holds for its compliant replacement p024 except where noted. The ground-truth
estimator is outside the scope of this audit (user request).

## What p023 does, per FAQ question

| FAQ question | Answer | p023 | Status |
|---|---|---|---|
| Progress/eval data for training or adaptation | No | Training rows come only from `rows_table` (FLAG train split, `split == "train"`, plus external sets). Dev rows (4,444 faces, 3,512 voices) are never in a training bank. No clustering, pseudo-labels or statistics from dev/eval inputs. | OK |
| Bengali speech to train an audio encoder | No | Audio encoders are frozen. Bengali is dropped twice from every external source: by language label (VoxBlink2 `bn/ben/bengali/bangla`, MAV-Celeb Bangla folders) and by automatic LID (VoxLingua107 top-1 Bengali). Training voice rows with LID Bengali or P(Bengali) > 0.5: 0 in every source. | OK |
| Public pretrained audio encoders | Yes, also if pretrained on VoxCeleb, VoxBlink2, Common Voice | WeSpeaker r293 / r34 (VoxCeleb2), SpeechBrain ECAPA (VoxCeleb1+2), WeSpeaker SimAM-ResNet100 (VoxBlink2, fine-tuned on VoxCeleb2), audeering w2v2-large-robust-24 layer 12 (its card lists Common Voice). All frozen. | OK (the FAQ now covers the audeering Common Voice question that was open) |
| Frozen age/gender models | Yes, documented | MiVOLO v2 (face age, gender), audeering 6-layer (voice age, gender). Frozen. The voice-to-face age map is a line fitted on training identities only. | OK |
| Gender information in the score | Yes, fixed formulation, no test statistics | `gender_agree`: + 0.03 x P(same gender) on no_gender lists. `degender`: the male-female direction (from training rows) is projected out on gender lists. Both fixed before testing. | OK |
| Any pretrained face encoder | Yes | FaceNet, ArcFace r100, VGG-Face fc7, CLIP ViT-L/14, FaRL B/16, OpenCLIP ViT-H/14. All frozen. | OK (FaRL and ViT-H were missing from declarations.md; added 2026-10-25) |
| External data, documented | Yes | FLAG train (+ teammate augmentations), VoxCeleb2 dev/test, MAV-Celeb v1 train, VoxBlink2 subset (South Asian folders first, Bengali excluded). | OK |
| Cohort normalisation with a training cohort | **No** (new; the 2026-10-05 email did not say this) | Not used: no p013-p023 member has `score.asnorm`. Plain cosine + fixed cue terms, family = equal mean. `tv1.score.Scorer` now refuses `asnorm`. | OK |
| Clustering test samples, co-occurrence | No | Each pair is scored from its own face and voice only. Caching by file sha1 returns the same embedding the file would get on its own. | OK |
| Deterministic encoder preprocessing (fixed windows, averaged) | Yes | Voice windows averaged per clip; face resize to 224. | OK |
| Leaderboard for system selection | Yes, not for parameters | Only to choose between finished systems. The list-language switch is dropped (below). | OK (p024) |
| Test-time augmentation / adaptation | TTA of the standard pipeline only | None. | OK |
| Code review of the top five | Full, reproducible train + inference pipeline with checkpoints | Systems are frozen with checksums; `tv2.system verify` reproduces p023 (max diff 4e-8, 2026-10-25); `tv2.evallists` scores new lists. No single release package yet. | To do |

## Open point: the age cue only on English lists (p022, p023)

The age agreement term is applied on English lists and not on Bangla lists. The switch reads list metadata (the language in the
list file name), is the same for every pair of a list and uses no test statistics. It was chosen by comparing candidate
systems (p021 with the cue on all lists, CodaBench 17.69, against p022 with the cue on English only, 17.42). The FAQ allows
leaderboard results for system-level selection, but asks teams to separate selection from "test-specific decision rules".
A reviewer could read a language-conditioned term as such a rule.

**USER DECISION 2026-10-25: dropped.** No score term may depend on the list language. `tv1.score.Scorer` and
`tv2.system.frozen_scorer` refuse `age_agree.langs` (and `asnorm`) unless `TV_LEGACY_SCORING=1`, which exists only to
reproduce p022/p023. The compliant replacement is p024 (`p024_fam6_d1_siglip_full_ageall`: p023's models, age cue on all
lists; CV 15.64, estimator 21.00 vs p023 20.38). Track-dependent terms stay: the FAQ itself gives a gender term on
no_gender trials as its example, and the gender/no_gender track defines the trial condition.

p022 and p023 used the switch: remove them from CodaBench once p024 has a CodaBench number.

## CodaBench submissions that break the FAQ

Remove from CodaBench if still listed (FAQ: "remove any non-compliant submission"):

| Sub | Reason |
|---|---|
| p003 | AS-norm against a training cohort (allowed by the 2026-10-05 email, forbidden by this FAQ) |
| p004, p008, p012 | per-list rank averaging (each score depends on the other trials of the list) |
| p005, p006, p009 | Tier A (list S-norm, within-list smoothing, whitening) |
| p007, p011 | built on the SKT-V3 Tier A scoring |
| p010 | SKT-V5, scoring not recorded in the ledger: check, remove if in doubt |

| p022, p023 | age cue switched by the list language (USER DECISION 2026-10-25); remove after p024 is scored |

p001, p002 (FOP baseline) and p013-p021 (tailor systems) comply.

## Before the code review (top five)

- Release repo without `ground_truth_estimator/`, the nayeem_v1 label-reading scripts and private data.
- One documented pipeline: extract embeddings -> train members (`tv2.run`, configs in the frozen system) -> family -> `tv2.evallists`.
- VoxBlink2 clips come from YouTube and some videos disappear: ship the exact speaker/clip id lists (`idsets`, `rows_snapshot`) and offer the embeddings to the reviewers.

## 2026-10-27: removal done
The user removed p003-p012, p022 and p023 from CodaBench (relayed 2026-10-27). p024 (17.25) is the compliant replacement.
