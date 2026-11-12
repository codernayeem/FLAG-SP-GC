# tailor_v15 PLAN (written 2026-11-13, before any v15 run or reading)

Target (USER 2026-11-13): eval estimator below 16.00 with a system that is compliant as delivered.
This file is also the pre-registration: every lane, variant and reading rule below is fixed before results exist.
Additions later are allowed, but they are dated and written here before they are read.

## 0. Mandate, in the user's terms
- Insight work has no rule limit: the eval set, the eval estimator and its pseudo-labels may be used in any way to
  learn what works (oracles, fitted blends, error anatomy).
- The final submission must comply with every rule: trained on permitted data, frozen encoders, each trial scored on
  its own, fixed scoring, no test statistics, no Bengali speech in any audio-encoder training.
- Design choices need no proof (USER 2026-11-13, after reading this plan: "we dont need to prove it, we will just say
  we used it"). The deliverable reports one method, not the search. Only fitted numbers (weights, cue values, gate
  parameters) have to come from training data, because the FAQ names them; plain mean has none.
- GPU is free for a couple of days. Do not stay on one saturated path. Be slow to call anything negative: the
  estimator carries about 1% label error. Track the dev estimator, but it is not the target.

## 1. Where we stand

| system | kind | ng_en | ng_bn | g_en | g_bn | eval est | CodaBench |
|---|---|---:|---:|---:|---:|---:|---:|
| p032 | dev-era best | 18.04 | 13.86 | 29.95 | 27.89 | 22.44 | 22.86 |
| **cand_c3_bag** | compliant, plain mean, 10 runs | 15.66 | 14.60 | 22.01 | 27.42 | **19.92** | **20.02** |
| best plain trio picked on eval labels | eval-selected | 14.65 | 14.32 | 25.36 | 25.35 | 19.92 | |
| per-track weights fitted on eval labels | not compliant | 13.92 | 11.88 | 23.19 | 23.66 | 18.16 | |
| per-cell weights fitted on eval labels | not compliant (language switch + fit) | 11.62 | 10.15 | 16.75 | 19.94 | 14.61 | |

Gap to the target: 3.9 points. What the table says:
1. The no_gender track averages 15.1, the gender track 24.7. The gender track holds almost all of the gap.
2. The fitted ladder 19.9 -> 18.2 -> 14.6 says the largest lever is not "better weights" but "different systems for
   English and Bangla". Those numbers are in-sample fits over hundreds of heads on 400-800 pairs, so they overstate it.
   An unfitted version of the same arithmetic, using 4-fold family means only: best family per cell
   (13.92 / 13.12 / 18.84 / 25.76) = 17.9; best family per track = 19.2.
3. One fact drives the gender track. The MLP tower reads 18.8 on gender/English and 29.9 on gender/Bangla; the linear
   head reads 25.8 on both. The MLP has an English-only gain of 7 points. If that gain carried to Bangla
   (g_bn about 20, ng_bn about 12.5), the MLP family alone would read about 16.3 and the c3 mix about 17.5, with no
   language switch at all.
4. The eval-like benchmark (training data only) does not see the MLP gain: it ranks the MLP worst on FLAG gender
   (27.1 vs 22.8). This no longer blocks anything (section 4): the MLP is a design choice and ships as such. The
   disagreement stays interesting as a clue to WHY the MLP wins on eval (H2).

Cell budget for 16.0: for example 13.0 / 12.0 / 18.0 / 21.0. Gender/Bangla must drop about 6 points.

## 2. Hypotheses and the test that decides each

| id | hypothesis | decisive test | lane |
|---|---|---|---|
| H1 | The MLP's Bangla loss is a language effect on the voice tower, not an identity effect | Restrict the Bangla lists to identity pairs that also occur in the English lists; compare MLP vs linear there. Then train face-MLP + voice-linear and the reverse | P0.5, A |
| H2 | The MLP gain comes from same-segment cues (expression and vocal affect of the same moment). Eval positives are same-segment pairs; our CV and benchmark pair a voice with a random face of the identity | Benchmark v2 with the listed FLAG train pairs (same segment) as positives; near-duplicate test on eval positives | P0.6, B |
| H3 | The MLP gain is partly the draw of 10 identities | Jackknife over eval identities; spread of MLP minus linear over benchmark draws | P0.1 |
| H4 | The FLAG-heavy late phase specialises the MLP on FLAG English voices | Late-phase variants with MAV v1/v2/v3 non-English and SA VoxBlink2 | A |
| H5 | Within a gender, male and female pairs need different features | Gender-specialist heads routed by the trial's own face gender | C |
| H6 | A per-trial language signal can replace the forbidden list-language switch | English probe trained on training voices, read on eval; gated mix of two fixed systems | D |
| H7 | The sg bundle's 1.7-point gain over p032's kind sits in one or two of its parts | Leave-one-part-out on sg_al618 | F1 |
| H8 | Language-independent physiology (vocal tract length, F0, face shape) adds signal on Bangla same-gender pairs | Cheap pre-test on FLAG train held-out ids before any full extraction | F2, F3 |

## 3. How results are read (fixed now)

The estimator is the judge. Its known error: about 1.2% of labels, cells +-0.6, overall +-0.3 to 0.5; it read
0.10-0.42 optimistic on six real uploads and ranked them correctly.

Every candidate gets the same reading table (`read.py`):
- eval est on the primary labels and on `labels_t65_70` (a result must hold on both);
- per-cell deltas and track means;
- paired jackknife over eval identities: delta vs the reference with one identity removed at a time, giving a spread
  for the delta itself (ten identities decide everything, so this is the real error bar);
- alone, and inside the reference composition (as a slot replacement and as an added member);
- dev estimator (information only; a dev rise above 2.0 is flagged, not vetoed);
- benchmark v2 where it exists (information only).

Null spread first (P0.1): two independent trainings of the same family already exist (split seed 0 and split seed 1
folds of sg and mlp). Their difference is the noise of one "4-fold family reading" and sets the bars below. Until it
is measured the bar is 0.5.

Verdicts:
- **WIN**: better than the reference by the bar or more inside the composition, on both label sets, jackknife spread
  not crossing zero, and then CONFIRMED by an independent retrain (split seed 1 folds). Screening about 100 families
  on a noisy judge makes the best one look about 1 point too good by chance; the confirmation run is what removes that.
- **LEAD**: better by 0.2 to the bar, or better in one track only. Kept and stacked with other leads.
- **OPEN**: inside the noise. Stays in the pool; may still help as a member (the MLP is worse alone on three of four
  readings and is half of our best system).
- **NEG**: worse by 1.0 or more alone AND not helpful in any composition, in two independent trainings. Nothing is called negative from one reading inside +-1.0.

## 4. Compliance design: how an eval insight becomes a shippable choice

Three kinds of things, kept apart in code and on disk:
- **Instruments** (`tailor_v15/instruments/`): anything fitted on eval labels or eval inputs (oracle weights, oracle
  heads, per-identity error maps). They answer questions. They never become a member, a weight or a statistic of a
  system. Their outputs are named `oracle_*`.
- **Candidates**: models trained on permitted data only, combined by plain mean, scored trial by trial with fixed
  scoring. The estimator ranks them.
- **Final system**: one candidate, frozen with `tv2.system freeze` + `verify`.

What may differ inside a final system:
- per track (gender / no_gender): member sets and cue terms. The FAQ's own example applies a term to one protocol.
- per trial, from the trial's own face and voice through frozen public models or components trained on training data:
  allowed by trial independence (lanes C and D).
- per list language: no (user decision 2026-10-25). D asks whether the per-trial route recovers its value.

What needs training data and what does not (USER 2026-11-13):
- Design (member families, architecture, loss, data recipe, which track uses which members): chosen freely, eval
  estimator included. No training-side proof is required; the description says what the system is.
- Fitted numbers the FAQ ties to training validation (ensemble weights other than a plain mean, cue weights, gate
  parameters, thresholds): the shipped value is the literal output of a script that reads training data only.
  Plain mean needs no value, so it stays the default.

Benchmark v2 (P0.6) is therefore an instrument, not a gate. It is built only as far as it answers H2 (do
same-segment positives explain the MLP gain) and supplies training-side values for the few fitted numbers: positives
= the listed same-segment FLAG pairs of the fold's held-out identities; unheard cells from held-out MAV v1/v2
identities speaking Urdu / Hindi; eval list shape; 32 or more draws so the spread over identity draws is visible.

Hard limits that stay in force during insight work: no linking of subjects to real identities (cluster ids only);
analyses are automatic, no hand inspection of eval samples drives a choice; no eval or dev item in any training bank;
no Bengali speech in audio-encoder training; raw data and features stay out of git; one GPU process at a time.

## 5. Phase 0: instruments and anatomy (CPU, about half a day, starts with the GPU queue)

| id | what | output | decides |
|---|---|---|---|
| P0.1 | Null spread of a family reading (split seed 0 vs 1), jackknife reader, two label sets | `read.py`, `null.csv` | the bars of section 3 |
| P0.2 | Error anatomy of cand_c3_bag per cell: identity-pair confusion matrix (cluster ids), share of the errors in the top 3 pairs, weak positives per identity, relation to predicted age gap, voice duration, face quality | `anatomy_c3.md` | whether g_bn is a few identity pairs or broad |
| P0.3 | Honest headroom: weights fitted on eval with identities left out (fit without identity i, score the trials of i), for global, per-track and per-cell weights | `oracle_nested.csv` | how much of 18.2 and 14.6 is real; the value of a language split |
| P0.4 | Single-modality ceilings on eval per encoder: face-face EER, voice-voice EER within English, within Bangla and across the two | `unimodal.csv` | whether Bangla voices lose speaker identity (voice side) or the head loses it |
| P0.5 | MLP vs linear anatomy: same identity pairs in both languages (H1); per-identity-pair score gaps; scoring-time ablation of each voice block and each face block in both families | `mlp_vs_lin.md` | which tower and which blocks carry the English-only gain |
| P0.6 | Near-duplicate test of eval positives, then benchmark v2 with same-segment positives (H2). Low priority: after P0.1-P0.5 | `bench2.py` | whether lane B is worth GPU time; source of fitted values |
| P0.7 | English probe: logistic regression on frozen voice embeddings, training voices only (`english` flag; no Bengali in the bank); accuracy on the eval lists by list language | `probe.csv` | whether lane D is possible |
| P0.8 | Free compositions from existing runs: no_gender = p032 block + sg + mlp, gender = sg + mlp (fold proxies predict about 19.2) | `cand_c6_trk` reading | first new candidate |
| P0.9 | Dev estimator for every reading above | column in the tables | overfit watch |
| P0.10 | Literature scan, two hours: FAME 2026 system papers, 2025-26 face-voice association, cross-lingual speaker traits | `LIT.md`, new variants dated here | ideas outside our own history |

## 6. Phase 1: wide screen (GPU, day 1 to 1.5)

Unit of work: a family = one change on a base config, FLAG folds 1-4, 3 seeds. Measured cost 19 min (linear) to
26 min (MLP), so about 60 families per GPU-day. Bases: `p2r1_sg_al618` (S) and `p2r1_mlp_sg_al618` (M).
Variants are rows of `families.tsv` (name, base, sets, lane, needs_code); the queue is resumable and skips trained runs.
Code-free rows start at once; rows that need code follow as the code lands (new modules under `tailor_v15/`, no edit
to committed files).

**Lane A: carry the MLP gain to Bangla (largest known lever, base M)**
| variant | change | code |
|---|---|---|
| A1 half_f / A2 half_v | MLP on the face tower only / on the voice tower only (faces do not change with language) | yes |
| A3 late_mav | late phase flag 0.3, mavv1 0.15, sa 0.25, savb 0.3 | no |
| A4 late_mav2 | as A3 with mavv2 (Hindi) 0.15 in main and late | no |
| A5 nolate / A6 late_lessflag | no late phase / late flag 0.25 | no |
| A7 vspk | voice blocks = speaker encoders only (drop aud24 l6/l12/l18, audemo) | no |
| A8 vnophon | drop aud24 l6/l18 + audemo, keep l12 | no |
| A9 langbal | half of each batch's voices non-English (`english` flag) | yes |
| A10 xl | cross-language voice consistency: same identity, English and non-English voice pulled together (3,387 identities have both) | yes |
| A11 ladv | language adversary (gradient reversal on the voice tower output, target `english`) | yes |
| A12 res | residual MLP: linear path plus zero-initialised MLP branch (`adapter` exists in tv1.model: check first) | maybe |
| A13 grid | hidden 512 / 2048; p_hidden 0.3 / 0.7; p_in 0.8 (5 families) | no |
| A14 wg0 / wg1 | w_wg 0 / 1 (2.0 now) | no |
| A15 siglip / steps3k / steps8k | loss; length | no |

**Lane B: same-segment cues (H2; both bases)**
B1 `same_video` 0.5 with `pair_level: segment`; B2 the same at 1.0; B3 B1 on the late phase only (code check).
Runs only if P0.6 shows eval positives are same-segment or v2 shows an effect; otherwise two families as a probe.

**Lane C: gender-track specialists (H5)**
C1 male-only and female-only trained heads, routed by the trial's face gender (frozen MiVOLO), both bases (code:
identity filter + routed scoring); C2 hard_batches 1.0 (every batch same-gender neighbours); C3 gender probability as
an extra input block of both towers (conditioning without routing).

**Lane D: per-trial language signal (H6; reading is free, shipping needs the user's OK, section 10)**
D1 upper bound from existing runs: list-language switch between two fixed plain-mean systems (instrument).
D2 the same switch driven by the P0.7 probe per trial: score = p_en * S_english-side + (1 - p_en) * S_other-side.
D3 the gate's parameters (probe weights, mixing rule) come from training data only; which two sides it mixes is design.

**Lane E: data levers that eval-shaped lists liked and dev never rewarded (both bases)**
E1 sa2x (sa 0.2, savb 0.2); E2 lateheavy (late sa 0.35, savb 0.35); E3 mavv2 0.05 and 0.10; E4 flag share 0.1 / 0.5;
E5 late from 0.6; E6 full current VoxBlink2 rows instead of the 32,326-row snapshot (needs an exact new snapshot).

**Lane F: features**
F1 leave-one-part-out on S (H7): p032's faces back; drop al618; drop audemo; hard batches off; standard late phase.
F2 voice physiology by fixed signal processing (F0 statistics, formant dispersion as a vocal-tract-length estimate,
harmonics-to-noise, jitter, shimmer): pre-test on FLAG + MAV + eval only (32 CPU cores); gate = same-gender AUC gain on
FLAG held-out identities; full extraction only after the gate.
F3 3D face shape coefficients from a small public 3DMM regressor: same pre-test and gate; needs a declaration entry.
F4 multilingual speech SSL features (one model, layer sweep on the small set first): gate = cross-language
same-speaker voice-voice EER on MAV bilingual speakers better than the current encoders; full extraction overnight
only after the gate.
F5 random-subspace members: 12 MLP runs, each on a random half of the face and voice blocks, read as one bag.

**Lane G: scoring terms on the new composition (CPU)**
Age term with voice-age confidence, gender weight on no_gender, degender: re-read once on the final composition only.
Their values are fitted numbers: they come from training data (benchmark v2 or CV), not from eval.

## 7. Phase 2: confirm, stack, bag (GPU, day 2 to 2.5)
1. Confirmation: every WIN and the top LEADs retrained on split seed 1 folds; read again.
2. Stacking: confirmed changes combined on one config per base (S2, M2); 2-way and 3-way stacks as families; a stack
   has to beat its best part.
3. Members for the final system: for each surviving family k1-k4 + a 6-seed full run (the c3 recipe; bagging took
   the MLP from 22.3 to 20.3).
4. Predefined compositions only, plain mean (`compose2.py`): global; per-track member sets; with and without the D
   gate. No search over member subsets on eval labels beyond the written list.
5. Optional: distil the final bag into one tower pair on training data (a smaller deliverable; ships only if it reads
   within 0.3 of the bag).

## 8. Phase 3: freeze, upload
- Freeze + verify each upload candidate; eval zip and dev zip; SYSTEMS-style record in `tailor_v15/NOTES.md`.
- One short sheet per candidate (`SYSTEM_<name>.md`): members, scoring, and for each fitted number the training-data
  script that produced it. Design choices are listed, not justified.
- Uploads: 15 allowed, 6 known used, up to 3 more from round 2 not recorded (section 10). v15 plans at most 4:
  one when a candidate reads 0.5 or more below 19.92 with a confirmed mechanism, then only for steps of 0.7 or more;
  2 always kept in reserve.

## 9. Milestones, expectations and stop rules

| milestone | reading | what gets us there | my estimate of the odds |
|---|---:|---|---|
| M1 | 19.2 | per-track member sets from existing runs (P0.8) | high |
| M2 | 18.0 | MLP gain partly carried to Bangla (A), plus E leads | fair |
| M3 | 17.0 | A fully lands, or the per-trial language gate (D) is cleared, plus C or B | possible |
| M4 | < 16.0 | two of the three big bets land together (A, D, a new signal from B / C / F) | a stretch |

I cannot promise M4. The unfitted arithmetic in section 1 puts today's families at 17.9 even with a perfect language
split, so below 16 needs a real model gain on the gender track on top. Each confirmed step is still a real
leaderboard gain, as c3 was.

Stop rules:
- A lane stops after its listed variants unless one is a LEAD or better.
- If P0.3 puts the honest per-cell oracle above 17.5, the language split is worth less than it looks: D drops to low
  priority and its GPU time goes to A, C and F.
- If P0.2 shows that 3 or fewer identity pairs hold more than half of the g_bn errors, the cell is draw-limited:
  the g_bn budget is relaxed and effort moves to the cells with broad errors.
- End of day 2 below M2: stop screening, bag the best confirmed set, freeze, and report what the anatomy says the
  ceiling is.

## 10. Decisions I need from the user (work starts without them; each blocks only its own item)
1. **Per-trial language gate (lane D)**: may a final system mix two fixed sub-systems by a language probability
   computed from the trial's own voice (probe trained on training voices, no Bengali)? It reads no list information,
   so it differs from the switch dropped on 2026-10-25, but an organiser could still read it as that switch by other
   means. I will measure it either way; shipping it is your call.
2. **MAV-Celeb v2 (English-Hindi, 84 identities)**: declared and extracted, dropped in tailor_v2 as neutral on dev.
   A4 / E3 put it back. Say no if there was another reason to keep it out.
3. **Round-2 upload results** (`6_noage`, `7_age_ng_only`, `8_all44`): were they uploaded? That fixes the upload
   budget at 6 or 9 used.
4. **`docs/declarations.md` is a committed file**: new models (F3, F4, any P0.10 idea) will be recorded in
   `tailor_v15/DECLARATIONS_ADD.md` until you say the committed file may be edited.

## 11. Risks
- **Selection on the judge**: about 100 families plus compositions read on 2,326 pairs of 10 identities. Guards:
  written variant lists, confirmation retrains, jackknife, two label sets, no fitting on labels in any candidate.
- **Rules**: ranking finished candidates on eval pseudo-labels is the reading of the FAQ the user accepted on
  2026-11-12. The delivered description states what the system is and where its fitted numbers come from; it makes
  no claim about how design choices were found. Not reopened here.
- **Estimator drift**: a system far from the six calibration points (for example a gated one) may sit outside the
  estimator's validated range. The first upload of a new mechanism is also a calibration point.
- **Dev collapse**: c3 is already +1.9 on the dev estimator. A candidate that gains on eval and loses more than 2.0 on
  dev is reported with both numbers before any upload.
- **Machine**: bank caches are 5-12 GB per new block combination (522 GB free; `tv1.cachetool` guard on); new feature
  passes over VoxCeleb2 read from E: (slow, 38 GB free there, nothing is written to it); queue is resumable.

## 12. Files and house rules
- Everything new lives in `tailor_v15/`: `PLAN.md`, `NOTES.md` (one dated section per item, every reading with its
  table), `families.tsv`, `queue.sh`, `read.py`, `bench2.py`, `compose2.py`, `instruments/`, `SYSTEM_*.md`.
- Committed files are not modified. Training appends rows to the committed `tailor_v7/results.csv`; they are moved to
  `tailor_v15/results_rows.csv` and the file restored after each batch (as in v13/compliant), unless a separate
  `TV_ROOT` proves clean.
- The FAQ documents are not touched.
- Every number in NOTES is labelled "eval estimator, not CodaBench" or "CodaBench (relayed)".

## 13. Order of work
1. Hour 0: `families.tsv` + `queue.sh`; GPU starts on the code-free rows in this order: A3, A4, A7, A14, F1 (5), E1-E3,
   A5, A6, A8, A13, A15, B1 probe.
2. Hours 0-6 on CPU beside it: P0.1, P0.8, P0.5, P0.2, P0.3, then P0.7, P0.4, P0.10, and P0.6 last.
3. Hours 6-12: code for A1/A2, A9-A12, C1; queue them; first reading table of the code-free rows.
4. Day 2: confirmations, stacks, D2, F gates and any extraction they justify.
5. Day 3: members, compositions, freeze, system sheets, upload candidates.
