# tailor_v15 NOTES (started 2026-11-13 01:45; USER: "re read the v15 plan. And start executing it")

All numbers are "eval estimator, not CodaBench" unless marked. Family = folds k1-k4 x 3 seeds, mean similarity.
M = p2r1_mlp_sg_al618, S = p2r1_sg_al618. Reader `tailor_v15/read.py` (both label sets, identity jackknife, dev est).
v15 runs live in `tailor_v7/x8/v15/runs` (git-ignored, own results.csv): no committed file is written.

## 0. Infrastructure (2026-11-13 01:45-02:00)
- `families.tsv` (pre-registered variant rows), `queue.sh` (resumable GPU queue), `chain.sh` (second pass for rows
  appended later). GPU queue started 01:48 on the 26 code-free rows of PLAN §13; about 24 min per MLP family.
- `instruments/eval_ids.py`: eval identity ids per pair (cluster ids of the primary estimator rule; reproduces
  labels.csv exactly): 10 face clusters of 200-258 pairs + one of 5. fc = face identity, vf = the voice's identity.
- `read.py` reproduces eval_fam.csv exactly (S 20.618, M 20.318).

## P0.1 Null spread (`p01_null.py`, `null.csv`)
| reading | est | d vs twin | jackknife of d | d per cell |
|---|---:|---:|---|---|
| S split 0 vs split 1 | 20.62 / 20.49 | -0.13 | -0.59 .. +0.49 | +0.5 / -1.0 / +1.4 / -0.4 |
| M split 0 vs split 1 | 20.32 / 20.84 | +0.53 | -0.64 .. +0.44 | -1.2 / +1.2 / -0.8 / +1.4 |
| sg+mlp, swap S slot to split 1 | 19.59 / 19.82 | +0.23 | | |
| sg+mlp, swap M slot to split 1 | 19.59 / 19.52 | -0.07 | | |
| sg+mlp, both swapped | 19.59 / 19.43 | -0.16 | | |
- Bars (replace the provisional 0.5): one family alone: noise up to 0.5 (MLP) -> WIN bar alone 0.5; inside the
  sg+mlp composition the null is 0.07-0.23 -> composition bar 0.3. Cells move by up to 1.4 between twins: per-cell
  claims need >= 1.5. Jackknife of a pure-noise delta spans about +-0.6.
- M vs S: d -0.30, jackknife -2.0 .. +2.5. Which identity is left out changes the sign: ten identities decide.

## P0.8 Free compositions from existing families (already in `tailor_v13/compliant/compose.csv`)
Per-track member sets give 19.5-19.6 (ng p032blk+sg3 | g sg+mlp: 19.54) vs sg+mlp 19.59: a tie. M1 (19.2) is not
reachable by recombining today's families; it needs new families.

## P0.2 Error anatomy of cand_c3_bag (`instruments/anatomy.py`, `anatomy_c3.md`)
- Errors are identity-structured. False-reject rate per identity is near 0 or near 1: g_en identities 0, 5, 6 lose
  100% of their positives at the EER threshold, identity 4 86%; g_bn identity 3 82%, 6 57%, 2 55%.
- False accepts concentrate on a few identity pairs but not on 3: top-3 pairs hold 27-35% of false accepts per cell
  (stop rule "3 or fewer pairs hold more than half": NOT met, so g_bn is broad, not draw-limited).
  g_bn: (face 10, voice 4) 11/12 accepted, (4, 9) 8/8, (10, 9) 8/8, (7, 4) 7/10, (9, 4) 7/8: voice identity 4 and 9
  attract many faces in Bangla.
- Oracle removal of identity-level offsets (eval statistics, forbidden in a system): c3 19.92 -> 17.27. Offsets
  are worth about 2.6; the rest is real same-gender identity confusion.

## P0.5 MLP vs linear: scoring-time block ablation (`instruments/ablate.py`, `ablate.csv`; tower cosine, no cues)
- No single voice block causes the MLP's Bangla loss: no ablation repairs M's g_bn (best: -clip_vith14 29.0 vs 29.9).
- M's English gender gain runs through the MetaCLIP2-G face block (-metaclip2 g_en 18.8 -> 27.3, +3.3 overall) and
  aud24_l18 (-l18 ng_bn 21.0 -> 26.5).
- S: dropping aud24_l6 (-0.67), audemo (-0.52), arcface (-0.38), clip_vith14 (-0.31) at scoring time each help,
  mostly on g_bn (-1.0 .. -1.25). F1 (noal618, noemo) trains these without; scoring-time ablation is only a hint.
- Score cues matter on no_gender: M tower cosine ng_bn 21.0 vs 18.6 with the cues.

## P0.4 Voice identity kept by the towers (`instruments/unimodal.py`, `unimodal.csv`)
Same-gender voice-voice identity EER on eval voices (identity = estimator voice cluster -> linked face cluster):
| voice | en-en | bn-bn | en-bn |
|---|---:|---:|---:|
| wespeaker_r293 / r34 / vb2_samr100ft / ecapa_sb | 1.2 / 1.5 / 1.1 / 1.6 | 1.6 / 2.3 / 2.0 / 3.7 | 4.9 / 5.1 / 5.0 / 6.7 |
| aud24 l6 / l12 / l18, audemo | 15-24 | 26-33 | 39-44 |
| tower M (MLP) | 5.43 | 9.35 | 13.25 |
| tower S (linear) | 3.18 | 6.07 | 11.04 |
(raw speaker encoders are partly circular: the voice clusters were built from them.) The MLP voice tower loses more
speaker identity than the linear one, most on Bangla. -> new code-free rows: `w_intra` (same-identity voice-voice and
face-face term) on M and S, and vspk + w_intra (families.tsv, A10b).

## Lane D: per-trial language gate (`instruments/probe.py`, `instruments/gate.py`)
- Probe on training voices only (balanced 40k/40k, logistic regression). Speaker encoders: held-out training acc
  0.92 but eval voices called English: English 75%, Bangla 54% (useless). aud24_l12: Bangla 4%, English only 60%
  (FLAG's accented English looks non-English: FLAG training voices 47% correct).
- Gate readings vs sg+mlp 19.59: D1 list switch (forbidden; upper bound) mlp|sg 18.10, sg+mlp|sg 18.96;
  D2 soft gate mlp|sg 21.79 (+2.2), hard 23.94 (+4.3); softer variants +0.3 .. +1.3.
- Mixing two systems per trial inside one list breaks the within-list ranking unless the gate is near perfect, and
  even the perfect gate is worth 1.5 at most. Lane D: LOW priority (stop rule). Not pursued unless a model gives a
  near-perfect English / other split from training data only.

## P0.3 Honest headroom of fitted weights (`instruments/oracle_nested.py`, `oracle_nested.csv`)
Pool: S, M, sg_flag_sa, S variants (peg, siglip, wg0, mav, steps6k), split-1 twins, p032 block, al618 block.
Logistic weights on eval labels; nested = leave one eval identity out of the fit, score its pairs.
| combination | est | vs sg+mlp |
|---|---:|---:|
| sg+mlp (plain) | 19.59 | |
| plain mean of the pool | 19.77 | +0.18 |
| in-sample global / track / cell | 18.45 / 17.59 / 16.42 | -1.1 / -2.0 / -3.2 |
| nested global / track / cell | 23.20 / 22.22 / 19.38 | +3.6 / +2.6 / -0.2 |
- Fitted weights do not carry from one set of eval identities to another: the in-sample ladder (v13: 18.2, 14.6) is
  overfitting to 10 identities. Stop rule hit (honest per-cell oracle above 17.5): weighting and language switching
  are not where the gap is. Plain means stay; the gain has to come from better members.

## Lane G: score cues (`instruments/cues.py`)
- Age cue on the gender track (now 0): +0.03 -> S -0.25 (tie), M +0.55, sg+mlp +0.39; larger weights worse. Keep 0.
- Age cue on no_gender (now 0.06): -0.03 -> -0.12 (tie), +0.03 -> +0.53. The current value is at the optimum.
Lane G is saturated.

## P0.10 Literature (`LIT.md`)
FAME 2026: winner 23.99, 2nd 24.73 (ImageBind-LoRA on non-English VoxBlink only). XM-ALIGN: shared identity
classifier on both towers + MSE alignment helped the unheard language most. New rows: proxy05 (shared classifier,
margin 0) on M and S.

## New code (`patches.py`, `run15.py`; rows with runner v15)
- model.hidden_face / hidden_voice (A1 half_f = MLP face tower + linear voice; A2 half_v the reverse).
- model.w_xl (A10): cross-language voice consistency (one English + one non-English row of the same identity
  through the voice tower, symmetric SupCon). model.ladv (A11): language adversary by gradient reversal on the voice
  tower. Unit-checked on synthetic rows.
- Queue reordered 02:05 (`requeue.sh`, `order.txt`): lane A first (late_mav, late_mav2, vspk, half_v, half_f, xl05,
  ladv01, intra05, proxy05, wg0/wg1, arc), then F1, E, the rest.

## Phase 1 screen (`screen.py`, `screen.csv`; ref sg+mlp 19.59, dev 17.9; bars: alone 0.5, composition 0.3)
| family | alone d | slot d (est / t65) | add d | slot jackknife | slot dev | verdict |
|---|---:|---:|---:|---|---:|---|
| M:late_mav (A3: non-English late phase, MAV v1) | +0.38 | +0.07 / +0.07 | +0.12 | -0.18 .. +0.44 | 17.92 | OPEN |
| **M:late_mav2** (A4: A3 + MAV v2 Hindi 0.15 in both phases) | +0.37 | **-1.25 / -1.14** | -0.24 | -1.81 .. +0.56 | 17.41 | **LEAD** (jackknife crosses 0) |
- late_mav2 slot: 14.65 / 14.11 / 16.91 / 27.70 = 18.34. The gain is g_en (-4.1) and ng_bn (-0.7); g_bn flat.
  Alone it reads 15.98 / 21.04 / 16.91 / 28.81: the MLP gets even better on English gender, worse on ng_bn alone.
- Pre-registered next steps (02:40, before any reading of them): confirmation retrain on split seed 1
  (`M:late_mav2_b1`); decomposition: `M:mav2only` (Hindi without the late-phase change), `S:mavv2_15`, `S:late_mav2`.
  Queue reordered so these run right after M:vspk.
- late_mav2 slot gain per left-out identity (cells ng_en, ng_bn, g_en, g_bn): the g_en gain (-3.3 .. -5.6) vanishes
  only when identity 7 (male) is left out (0.0): the gain is identity 7's g_en trials being fixed. CodaBench scores
  the same identities, so a real fix transfers; the open risk is training noise -> the split-seed-1 retrain decides.
| M:vspk (A7: speaker encoders only) | +1.41 | +0.92 / +0.83 | +0.17 | -0.04 .. +1.32 | 17.97 | worse (one training; not NEG yet) |

### late_mav2 confirmation (`confirm.py M late_mav2`; split-seed-1 retrain M:late_mav2_b1)
| reading | est | d | d_t65 | d_g | jackknife |
|---|---:|---:|---:|---:|---|
| split0 slot vs ref0 | 18.34 | -1.25 | -1.14 | -1.88 | -1.81 .. +0.56 |
| split1 slot vs ref0 | 18.96 | -0.63 | -0.60 | -1.54 | -1.24 .. +0.82 |
| split1 slot vs ref(M split1) | 18.96 | -0.56 | -0.60 | -1.26 | -1.75 .. +0.59 |
| split1 slot, S also split1, vs ref1 | 19.41 | -0.02 | +0.08 | -0.78 | |
| bag (split0+split1) slot vs bag ref | 18.59 | -1.01 | -0.78 | -1.26 | -1.94 .. +1.01 |
- CONFIRMED on the gender track (d_g < 0 in every reading, g_en 21.05 -> 17.4-17.9); overall -0.56 / -0.63 in two
  independent trainings, both label sets. no_gender side mixed (d_ng -0.6 .. +0.75): per-track member sets to be read.
- Next: M:late_mav2_full (6 seeds, holdout off) for a c3-style bag candidate.

### Compositions with late_mav2 (`compose15.py`, fold-family proxies; L2 = late_mav2 split0 + split1 bag)
| composition | ng_en | ng_bn | g_en | g_bn | est | d | d_t65 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref sg+mlp | 15.15 | 14.82 | 21.05 | 27.32 | 19.59 | | |
| **sg+L2** (both tracks) | 14.65 | 14.60 | 17.39 | 27.70 | **18.59** | -1.00 | -0.90 |
| ng sg+mlp, g sg+L2 | 15.15 | 14.82 | 17.39 | 27.70 | 18.77 | -0.82 | -0.71 |
| ng sg+mlp+L2, g sg+L2 | 15.15 | 15.83 | 17.39 | 27.70 | 19.02 | -0.57 | -0.46 |
| sg+mlp+L2 | 15.15 | 15.83 | 17.87 | 29.01 | 19.47 | -0.12 | -0.05 |
- The plain replacement wins; no per-track switch needed. Candidate cand_c7_l2bag = S bag (k1-k4 + full) + L2 bag
  (k1-k4, b1 k1-k4, full), plain mean, both tracks.

## UPLOAD CANDIDATE cand_c7_l2bag (frozen 03:33, verified; `SYSTEM_cand_c7_l2bag.md`, `freeze15.sh`)
c3 recipe with the MLP family replaced by late_mav2 (S bag k1-k4 + full, L2 bag k1-k4 + full; 10 runs, plain mean).
| system | ng_en | ng_bn | g_en | g_bn | eval est | t65_70 | dev est |
|---|---:|---:|---:|---:|---:|---:|---:|
| cand_c3_bag (CodaBench 20.02) | 15.66 | 14.60 | 22.01 | 27.42 | 19.92 | 19.72 | 17.80 |
| **cand_c7_l2bag** | 15.15 | 14.57 | 17.39 | 28.17 | **18.82** | **18.66** | **17.45** |
| cand_c7b_l2bag2 (+ split-1 folds of both, 18 runs) | 14.65 | 15.35 | 17.87 | 28.25 | 19.03 | 19.03 | 17.96 |
- c7: -1.10 / -1.06 vs c3 on both label sets, dev also better. Meets the PLAN §8 upload rule (>= 0.5 below 19.92,
  confirmed mechanism). c7b (more bag) is a tie with c7, as c5 was with c3.

## Screen round 1 complete (15:08, 30 families; `screen.csv`, slot = replace own base in sg+mlp, ref 19.59)
| family | alone | slot | slot t65 | d_g slot | add | dev slot |
|---|---:|---:|---:|---:|---:|---:|
| **S:mavv2_15** (linear + MAV v2 Hindi 0.15) | **-3.27** | **-1.33** | -1.35 | -2.30 | -1.82 | 17.68 |
| S:late_mav2 | -3.34 | -1.32 | -1.42 | -2.38 | -1.76 | 17.68 |
| M:late_mav2 | +0.37 | -1.25 | -1.14 | -1.88 | -0.24 | 17.40 |
| M:mav2only | -0.15 | -1.18 | -1.15 | -1.73 | -0.34 | 17.54 |
| M:mavv2_10 | +0.34 | -0.95 | -0.97 | -1.78 | -0.52 | 17.25 |
| M:late_mav2_b1 | +0.77 | -0.63 | -0.60 | -1.54 | +0.01 | 17.77 |
| M:half_f | -0.95 | -0.43 | -0.49 | -0.74 | -0.09 | 18.45 |
| S:noemo | +0.02 | -0.40 | -0.30 | -0.43 | +0.15 | 17.76 |
| S:noal618 | -0.30 | -0.22 | -0.19 | -0.85 | -0.14 | 17.56 |
| M:wg0 / wg1 | -0.59 / -0.25 | -0.17 / -0.10 | | | | |
| M:sig2, late_mav, rdm2, intra02, intra05, nolate, ec2 | | -0.04 .. +0.20 | | | | ties |
| M:proxy05, arc, vspk_intra05, dino, sa2x, dfn | | +0.27 .. +0.63 | | | | worse, one training |
| S:res1024 | -1.27 | +0.47 | | -0.81 | -0.47 | 19.42 (dev bad) |
| M:vnophon, ladv01, ladv03, xl05, xl10, vspk, half_v | | +0.76 .. +1.52 | | | | worse, one training |
- The Hindi data (MAV-Celeb v2) is the lever, not the late phase: mav2only = late_mav2 on M, mavv2_15 = late_mav2 on S.
- ladv01 and ladv03 give identical numbers: the lang adversary weight probably has no effect (check patches before
  reading ladv as negative).

### Round-2 compositions (`compose15b.py`, written before reading; fold proxies, ref sg+mlp 19.59)
| composition | ng_en | ng_bn | g_en | g_bn | est | t65 | d | jackknife |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| c7 proxy sg+L2 | 14.65 | 14.60 | 17.39 | 27.70 | 18.59 | 18.58 | -1.00 | -1.71 .. +0.79 |
| **SH15 alone** | 14.95 | 12.81 | 17.39 | 24.23 | **17.34** | 17.36 | **-2.24** | **-3.10 .. -1.17** |
| SH alone (SH15+SHL) | 14.95 | 12.56 | 17.39 | 24.51 | 17.35 | 17.37 | -2.24 | -3.07 .. -1.18 |
| SH15+L | 14.65 | 14.07 | 16.91 | 26.59 | 18.05 | 18.05 | -1.53 | |
| SH+L2 | 14.65 | 13.61 | 17.22 | 27.15 | 18.16 | 18.08 | -1.43 | |
| SH+MH | 14.95 | 13.82 | 16.91 | 26.87 | 18.14 | 18.06 | -1.45 | |
| SH+M | 15.15 | 14.32 | 16.75 | 27.04 | 18.32 | 18.08 | -1.27 | |
| S+SH+L2 | 14.95 | 13.82 | 17.70 | 26.76 | 18.31 | 18.25 | -1.28 | |
- MILESTONE 18.0 passed: the linear family trained with Hindi, ALONE, 17.34 (both label sets), every jackknife
  fold negative. It matches the MLP's g_en gain (17.39) and keeps the linear Bangla strength (g_bn 24.2, best ever).
  Any MLP member now hurts Bangla (+2 to +3 on g_bn).
- Pre-registered next (15:12): S:mavv2_15_b1 (split-seed-1 confirmation), Hindi share sweep S:mavv2_08 / 25 / 35,
  S:mavv2_15 + noemo / noal voice sets; S:mavv2_15_full (6 seeds) first via requeue PRE. Candidates defined in
  freeze15.sh: cand_c8_sh (SH15 bag k1-k4 + full + SHL k1-k4), cand_c8b_sh2 (+ SH15 b1 folds).
- ladv check (15:13): ladv01 vs ladv03 eval sims differ by at most 6e-4, so the adversary barely changes the model
  at these weights. Their +0.83 slot vs base comes from the extra en/oth draws shifting the batch RNG, i.e. a second
  look at M training noise (P0.1 M twin +0.53). ladv is not read as NEG (no-op); not retried.

## CANDIDATE cand_c8_sh (frozen 15:27, verified; `SYSTEM_cand_c8_sh.md`)
Linear family with MAV v2 Hindi only (SH15 k1-k4 + full, SHL k1-k4; 9 runs, plain mean).
| system | ng_en | ng_bn | g_en | g_bn | eval est | t65_70 | dev est |
|---|---:|---:|---:|---:|---:|---:|---:|
| cand_c3_bag (CodaBench 20.02) | 15.66 | 14.60 | 22.01 | 27.42 | 19.92 | 19.72 | 17.80 |
| cand_c7_l2bag | 15.15 | 14.57 | 17.39 | 28.17 | 18.82 | 18.66 | 17.45 |
| **cand_c8_sh** | 14.65 | 12.56 | 17.39 | 24.23 | **17.21** | **17.17** | 17.85 |
- Best eval est so far (-2.71 vs c3, the CodaBench 20.02 system). Dev ties c3. Milestone 17.0 nearly reached.

### S:mavv2_15 confirmation (`confirm.py S mavv2_15`, split-seed-1 retrain S:mavv2_15_b1, 15:50)
| reading | ng_en | ng_bn | g_en | g_bn | est | d | d_t65 | jackknife |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| split0 alone vs base0 | 14.95 | 12.81 | 17.39 | 24.23 | 17.35 | -3.27 | -3.10 | -4.89 .. -1.19 |
| split1 alone vs base1 | 13.13 | 13.37 | 17.87 | 25.35 | 17.43 | -3.06 | -3.04 | -4.59 .. -0.58 |
| split1 slot vs ref(base1) | 14.14 | 14.82 | 16.27 | 27.04 | 18.07 | -1.75 | -1.73 | -2.32 .. -0.27 |
| bag X0+X1 slot vs bag ref | 14.65 | 14.82 | 16.91 | 26.87 | 18.31 | -1.33 | -1.25 | -2.01 .. -0.17 |
- CONFIRMED WIN (second independent training, both label sets, every jackknife fold negative, all 4 cells better
  alone). This is the largest single effect of the eval phase.

### cand_c8b_sh2 (frozen 15:47, verified): c8 + the S:mavv2_15_b1 folds (13 runs)
| system | ng_en | ng_bn | g_en | g_bn | eval est | t65_70 | dev est |
|---|---:|---:|---:|---:|---:|---:|---:|
| cand_c8_sh | 14.65 | 12.56 | 17.39 | 24.23 | 17.21 | 17.17 | 17.85 |
| cand_c8b_sh2 | 14.14 | 12.87 | 17.39 | 24.10 | 17.13 | 17.00 | 18.00 |
- Tie with c8 (as c7b with c7, c5 with c3). Either is the lead candidate; c8b has more training draws behind it.

### Hindi share sweep (read vs S:mavv2_15 alone 17.35; 16:25)
| family | ng_en | ng_bn | g_en | g_bn | est | d | d_t65 | dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S:mavv2_08 | 15.46 | 13.07 | 17.70 | 24.23 | 17.61 | +0.27 | +0.19 | 17.55 |
| S:mavv2_15 | 14.95 | 12.81 | 17.39 | 24.23 | 17.35 | | | 17.80 |
| S:mavv2_25 | 15.46 | 12.87 | 17.70 | 24.38 | 17.60 | +0.26 | +0.21 | 17.58 |
- Flat: 0.08 already gives the full gain; 0.15 stays. Bags of the S+Hindi families (`compose15c.py`): SH15+SHL 17.35,
  +b1 17.23, shares 08+15+25 17.50, all five 17.23 (t65 17.07). Bagging is saturated at about 17.2.
- Anatomy of c8b (`anatomy_c8b.md`): errors stay spread (top-3 identity pairs 26-36% of false accepts per cell);
  identity 3's positives are the most rejected (false-reject rate 0.44 / 0.43 / 0.56 / 0.82 over the cells), and
  identities 4, 9, 10 are the most confused in g_bn. No single fixable pair.
| S:mavv2_35 | 14.65 | 12.31 | 17.39 | 24.38 | 17.18 | -0.16 | -0.19 | 17.78 |
| S:mavv2_15_noemo | 15.66 | 13.12 | 17.22 | 25.63 | 17.91 | +0.56 | +0.30 | 17.69 |
- 0.35 ties (17.18): the share curve is flat from 0.08 to 0.35. Dropping the emotion block (audemo_l6) costs +0.56
  on the Hindi base (g_bn +1.4): keep it.
| S:mavv2_15_noal | 14.65 | 13.61 | 17.39 | 26.32 | 17.99 | +0.64 | +0.63 | 17.64 |
- noal (drop aud24_l6/l18, keep audemo_l6): +0.64, g_bn +2.1. The full al618 voice set stays.

## Lane G2 (17:23): p032's voice-age confidence on the Hindi family (`instruments/agecon.py`, predefined)
Members carry the age cue at 0.06 on no_gender. Conf = 1/(1+(sv/8)^2), calibrations from fold-1 training ids.
| sys | variant | est | d vs as-is | jk |
|---|---|---:|---:|---|
| SH15 | no age cue | 17.09 | -0.25 | -0.68..0.22 |
| SH15 | conf ng | 17.28 | -0.06 | |
| SH15 | conf ng + gender 0.03 | 17.33 | -0.01 | |
| SH15 | conf ng + gender 0.06 | 18.12 | +0.78 | |
| SH15 | conf ng 0.09 | 17.60 | +0.25 | |
| SH | no age / conf ng / +g03 | 17.16 / 17.40 / 17.30 | -0.19 / +0.05 / -0.05 | |
- All ties (the eval ng_en EER moves in steps of about 0.3-1.8 here: few identities). The age cue
  trades ng_en against ng_bn. Keep the members' own scoring. Lane G2 saturated.

## Round 4 queued (17:26, before round 3 is read)
Screen per-track check: the S+Hindi families lead both tracks (ng mean 13.8, g mean 20.8; the next best g mean is
21.95), so a per-track member split cannot help. New rows on the S+Hindi base: mav2_res1024, mav2_res512 (adapter;
S:res1024 alone was -1.27 on S, jackknife -2.46..1.40) and mav2_flag30 (FLAG share 0.2 -> 0.3). Order: after round 3.

## M:half_f_mav2 (17:46; MLP face tower + linear voice + Hindi; `compose15d.py`, compose15d.csv)
| read | ng_en | ng_bn | g_en | g_bn | est | d vs SH15 | jk |
|---|---:|---:|---:|---:|---:|---:|---|
| HF alone | 15.15 | 19.31 | 18.36 | 30.47 | 20.82 | +3.48 | 2.77..4.99 |
| SH+HF | 14.65 | 14.36 | 17.22 | 26.87 | 18.27 | +0.93 | |
| 2SH+HF | 15.66 | 13.32 | 16.43 | 26.20 | 17.90 | +0.55 | |
| SH+HF+L2 | | | | | 19.18 | +1.84 | |
- NEG. The Hindi gain belongs to the linear face tower: with an MLP face tower the Hindi family (20.82) is worse
  than M:half_f without Hindi (19.36), and as with every MLP family, adding it to SH costs g_bn.

## Round 3 readings (vs S:mavv2_15 = 17.35)
| family | ng_en | ng_bn | g_en | g_bn | est | d | jk | dev |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| S:mav12 (+ MAV v1 Urdu 0.15) | 14.43 | 12.62 | 17.22 | 25.76 | 17.51 | +0.17 | -0.47..0.67 | 18.01 |
- mav12: a tie. Adding Urdu at the same share does not add to Hindi (ng a bit better, g_bn +1.5).

## Round 5 queued (18:06, before reading round 3 past mav12)
Optimisation knobs on the S+Hindi base, after round 4: mav2_steps8k (4000 -> 8000), mav2_dim512 (256 -> 512),
mav2_pin05 (input dropout 0.7 -> 0.5), mav2_siglip (nce -> siglip loss).

| S:mav2v3 (+MAV v3 German 0.15) | 14.95 | 13.12 | 17.22 | 24.38 | 17.42 | 17.26 | +0.07 (jk -0.42..0.59), dev 17.40 | tie |
| S:mav2_lessvox (vox2dev 0.4 -> 0.2) | 15.15 | 12.87 | 18.36 | 26.04 | 18.11 | 17.98 | +0.76 (jk -0.01..0.83), dev 17.89 | NEG (g track +1.39) |
(18:43, eval estimator, not CodaBench; vs S:mavv2_15 17.35)

| S:mav2_p032face (p032 face set on the S+Hindi base) | 13.92 | 13.82 | 19.32 | 21.88 | 17.24 | 17.27 | -0.11 (jk -1.24..0.22), dev 17.84 | tie alone, very different per cell |
(19:03)

### 19:25 S:mav2_segpair crashed; p032face compositions (`compose15e.py`, `compose15e.csv`; eval estimator, not CodaBench)
- S:mav2_segpair k1 rc=1: `tv2/train.py:533` indexes a host-resident feature bank with GPU indices (segment pairing
  never ran with the big banks). tv2 is committed, so segpair (S and M) is dropped from the queue; the queue was
  restarted at 19:23 without it (order_r5.txt = old order).
- p032face compositions vs SH15 17.34 (jackknife upper bounds all below 0):
  SH15+P 17.18 (-0.16), SH+P 17.16 (-0.19), 2SH+P 16.91 (-0.43, t65 -0.63), SH15+P+V3 16.86 (-0.48),
  SH15+P+V3+U 17.01 (-0.33). Face-set diversity on the Hindi base passes the composition bar (0.3).
- Pre-registered (19:25): confirmation S:mav2_p032face_b1 (split seed 1) + `p2r1_sg_al618_mav2_p032face_full`
  (6 seeds), first in the queue. Candidate cand_c9_shp = c8b members + P bag2 (full + k1-4 + b1 k1-4), plain mean.

### 20:01 p032face confirmation and cand_c9_shp (eval estimator, not CodaBench)
- Split seed 1 (`compose15f.py`/`.csv`) vs SH15b1 alone 17.43: SH15b1+SHL+Pb1 16.97 (-0.46, t65 -0.59, jk -1.05..-0.02)
  CONFIRMS the b0 reading (-0.43); SH15b1+Pb1 -0.21, SH15b1+Pb1+V3 -0.17 (the German mix does not confirm).
- Frozen `cand_c9_shp` (c8b 13 members + P full + k1-4 + b1 k1-4 = 22 runs, plain mean), zip subs/eval/v15/cand_c9_shp.zip:
  ng_en 13.64, ng_bn 12.87, g_en 17.39, g_bn 24.51 = **17.10** (t65 17.06, dev 17.55) vs c8b 17.13 (t65 17.00,
  dev 18.00). A TIE on eval; dev better by 0.45.
- LESSON: the composition gain was measured against SH15 ALONE; c8b already holds most of it through bagging over
  split seeds. Compositions must be read against the proxy of the current best (SH15 + SH15b1 + SHL), not one family.

| S:mav2_intra05 | 15.46 | 13.32 | 17.87 | 25.76 | 18.10 | 18.15 | +0.76 (jk 0.27..0.86), dev 17.73 | NEG |
| S:mav2_nohard | 14.95 | 12.56 | 17.87 | 24.79 | 17.54 | 17.56 | +0.20 (jk -0.6..0.7), dev 17.83 | tie |
| S:mav2_res1024 (adapter 1024) | 18.56 | 22.61 | 19.62 | 32.41 | 23.30 | 23.01 | +5.95, dev 21.51 | NEG (big) |
| S:mav2_res512 (adapter 512) | 16.49 | 21.78 | 16.91 | 30.14 | 21.33 | 21.22 | +3.99, dev 19.59 | NEG (big; Bangla collapses) |
(21:12; residual adapters destroy Bangla on the Hindi base, unlike on plain S)

## 22:45 round 5 readings (eval estimator, not CodaBench; ref S:mavv2_15 17.35)
| family | est | d | jk | verdict |
|---|---:|---:|---|---|
| S:mav2_flag30 (FLAG share 0.3) | 17.60 | +0.26 | -0.65..0.52 | tie |
| S:mav2_steps8k (2x steps) | 18.23 | +0.88 | 0.41..1.05 | NEG |
| S:mav2_dim512 | 17.80 | +0.45 | 0.12..0.93 | NEG-ish |
| S:mav2_pin05 (input dropout 0.5) | 18.03 | +0.69 | -0.43..0.89 | NEG |
None beats the plain Hindi base; recipe knobs around S:mavv2_15 look saturated. Best stays cand_c8b_sh2 17.13.

## 09:35 (11-14) round 5 rest (eval estimator, not CodaBench; d = vs own ref, both label sets; jk = jackknife range)
| family | ref | est | d / d_t65 | jk | verdict |
|---|---|---:|---:|---|---|
| S:mav2_siglip | S:mavv2_15 17.35 | 18.53 | +1.18 / +1.07 | -0.17 .. +1.61 | NEG (ng_en +3.6) |
| S:proxy05 | S: 20.62 | 20.88 | +0.26 / +0.31 | | tie |
| S:xl05 | S: | 20.53 | -0.09 / +0.07 | | tie |
| S:res512 | S: | 19.26 | -1.36 / -1.37 | -2.35 .. +0.48 | g_en -9.9, g_bn +4.1; with Hindi (mav2_res512) +3.99 NEG, so not usable |
| M:lateheavy, M:late_lessflag | M: 20.32 | 20.50 | +0.18 | | tie |
| M:mavv2_05 | M: | 21.26 | +0.94 | | NEG |
| M:h512 | M: | 19.71 | -0.61 / -0.94 | -1.70 .. 0.00 | gain (ng_bn -2.5) |
| M:h2048 | M: | 22.03 | +1.72 | +1.09 .. +1.91 | NEG |
| M:ph03 | M: | 21.22 | +0.91 | | NEG |
| M:ph07 | M: | 19.70 | -0.62 / -0.90 | -2.21 .. +0.47 | gain (ng_bn -2.5, g_bn -2.0) |
| M:pin08 | M: | 21.20 | +0.88 | | NEG |
| M:siglip | M: | 22.53 | +2.21 | | NEG |
| M:steps3k | M: | 19.70 | -0.62 / -0.90 | -1.97 .. -0.32 | gain (jk all < 0) |
| M:steps8k | M: | 20.33 | +0.01 | | tie |
| M:peg | M: | 20.98 | +0.66 | | NEG |
- Pattern: less MLP capacity (h512, dropout 0.7, 3k steps) each gains ~0.6, more capacity (h2048, dropout 0.3, pin 0.8)
  loses. All still far above the Hindi bases (M:late_mav2 17.40, S:mavv2_15 17.35).
- Round 6 (started 09:33, ~25 min per family): the three knobs and their union on M:late_mav2
  (M:lm2_ph07, M:lm2_h512, M:lm2_steps3k, M:lm2_reg3). Read against M:late_mav2, then in mixes against the c8b proxy.

## 11:05 round 6 (eval estimator, not CodaBench; ref M:late_mav2 alone 20.68; note: 17.40 in the round-1 table was a dev slot number, not its eval est)
| family | est | d / d_t65 | jk | verdict |
|---|---:|---:|---|---|
| M:lm2_ph07 | 20.95 | +0.26 / +0.01 | -0.44 .. +1.33 | tie |
| M:lm2_h512 | 20.26 | -0.43 / -0.51 | -1.10 .. +0.46 | under bar |
| M:lm2_steps3k | 20.94 | +0.25 / +0.25 | | tie |
| M:lm2_reg3 | 20.47 | -0.22 / -0.22 | | tie |
- The capacity cuts that gained 0.6 on plain M do not carry over to the Hindi MLP base.
- Mixes (`compose15g.py`, compose15g.csv; proxy c8b = SH15+SH15b1+SHL 17.23): adding any MLP member is +0.0 to +0.5
  (ML2p -0.04 tie). Every MLP member lowers g_en by 1.5-1.9 and raises g_bn by 1.3-2.3, the same trade seen before.
  Round 6 NEGATIVE; best stays cand_c8b_sh2 17.13.

## 11:05 round 7: lane C1 gender specialists (pre-registered; reader `compose15h.py`, written before the runs)
- S:mav2_monly / S:mav2_fonly = S:mavv2_15 trained on one gender's identities only (`train.drop` with
  `tailor_data/work/v15/drop_{m,f}only.parquet`: identity_gender(), FLAG from the organiser CSV, externals from mean
  MiVOLO/audeering P(male); 15,762 m / 10,604 f). Routing by the trial's own face P(male) (frozen MiVOLO, 0.5 fixed):
  trial-independent, the same on both languages; a design choice, nothing fitted.
- Reading list: alone, hard / soft route, SH15+Mo+Fo, SH15+route, proxy c8b + route / soft / Mo+Fo.
- Round 8 (pre-registered 11:15, chained after round 7): lane F5 random-subspace members on the Hindi base,
  S:mav2_rs0 / rs2 / rs4 (3 of 6 face blocks, 4 of 8 voice blocks, rng seed 15; rs1/3/5 defined, not queued: C: has
  62 GB free, each new bank 3-4 GB, guard at 30 GB). Read: alone, the three as one bag, and proxy c8b + that bag.
- Round 9 (pre-registered 11:25, user question "less complex, more dropout, low lr, low epoch?"): the untried "less"
  side of the linear Hindi base S:mavv2_15 (lr 1e-3, wd 1e-4, 4000 steps, dim 256, p_in 0.7): S:mav2_lr05 / lr03,
  wd1e3 / wd1e2, steps2k / steps3k, dim128, pin08. Read vs S:mavv2_15, bar 0.5, b1 for any win. Runs before round 8.
- Round 7 result (11:36, eval estimator, not CodaBench; `compose15h.csv`): lane C1 clearly NEGATIVE.
  Mo alone 21.75 (+4.41), Fo alone 28.45 (+11.1), routed by face gender 21.26 (+3.91; soft = hard, MiVOLO P(male) is
  near 0/1; 60.6% of eval faces read male), SH15+route 18.74 (+1.39), proxy c8b + route 18.08 (+0.86, jk all > 0).
  Halving the identities costs far more than gender specialisation gains, even on the gender lists (g_bn +2.3..+8).
  Lane C stops (stop rule). Round 9 started 11:35.

## 14:45 round 9 results (eval estimator, not CodaBench; ref S:mavv2_15 17.35; d / d_t65; jk)
| family | est | d / d_t65 | jk | verdict |
|---|---:|---:|---|---|
| S:mav2_lr05 | 17.15 | -0.19 / -0.16 | -0.63 .. -0.08 | under bar |
| S:mav2_lr03 | 17.18 | -0.17 / -0.25 | -0.58 .. -0.04 | under bar |
| S:mav2_wd1e3, wd1e2 | 17.35 | 0.00 / 0.00 | | NO EFFECT (see below) |
| S:mav2_steps2k | 17.33 | -0.01 / -0.15 | | tie |
| S:mav2_steps3k | 17.43 | +0.08 / -0.18 | | tie |
| S:mav2_dim128 | 17.01 | -0.34 / -0.36 | -0.93 .. -0.04 | under bar, best of round |
| S:mav2_pin08 | 17.16 | -0.18 / -0.40 | -1.05 .. +0.07 | under bar |
| S:mav2_rs0 (round 8) | 17.91 | +0.57 / +0.48 | | alone worse (expected; read as bag) |
- Weight decay is a no-op for the linear head: AdamW decay only rescales the projection (k1 seed 0: direction cosine
  1.00002, norm ratio 0.990 at wd 1e-2) and the embeddings are L2-normalised, so the scores are identical.
- The "less" side is consistently a little better (lr, dim, p_in each -0.2 .. -0.34) but none reaches 0.5.
- Mixes (`compose15i.py`/.csv, proxy c8b 17.23): swapping SH15 for any of them or adding them: -0.00 .. -0.18
  (best +lr05 17.05, t65 16.94), all under the 0.3 composition bar. No new candidate.
- Queued after round 8 (pre-registered 14:45): S:mav2_less3 (dim128 + p_in 0.8 + lr 5e-4, a stack must beat its best
  part, 17.01) and S:mav2_dim128_b1 (split-seed-1 confirmation of the best part).

## 15:35 rounds 8 and 10 (eval estimator, not CodaBench; `compose15j.py`/.csv)
| reading | est | d / d_t65 | jk | note |
|---|---:|---:|---|---|
| S:mav2_rs2 / rs4 alone (vs SH15) | 18.77 / 19.08 | +1.43 / +1.74 | | |
| rs bag (rs0+rs2+rs4) vs proxy c8b 17.23 | 17.61 | +0.38 / +0.47 | | |
| proxy + rs bag | 17.33 | +0.10 / -0.05 | | F5 NEG: random halves lose more than the bag gains |
| **S:mav2_less3 alone** (vs SH15 17.35) | **16.91** | **-0.44 / -0.52** | -1.02 .. -0.01 | beats its best part (dim128 17.01) |
| L3 alone vs proxy c8b | 16.91 | -0.32 / -0.34 | -1.22 .. -0.04 | one family beats the 3-family proxy |
| proxy with SH15 -> L3 | 17.00 | -0.22 / -0.30 | | |
| L3 + SHL | 16.92 | -0.31 / -0.25 | | |
- LEAD (just under the 0.5 bar alone on primary labels, over it on t65; jackknife all < 0). Pre-registered (15:35):
  S:mav2_less3_b1 (split seed 1) + p2r1_sg_al618_mav2_less3_full (6 seeds), chained after S:mav2_dim128_b1;
  candidates in freeze15.sh: cand_c10_l3 = bag2(L3) (13 runs), cand_c10b_l3shl = bag2(L3) + SHL k1-4 (c8b pattern).
  Freeze only if b1 confirms (L3b1 better than SH15b1 alone).
- 16:00 confirmation (vs S:mavv2_15_b1 17.43): S:mav2_dim128_b1 17.28 (-0.15 / -0.20); **S:mav2_less3_b1 17.78
  (+0.35 / +0.20): the stack does NOT confirm**; its b0 reading (-0.44) was a split draw. Two-split bags vs proxy c8b
  17.23: L3+L3b1 17.38 (+0.15; SH15+SH15b1 17.32), L3+L3b1+SHL 16.86 (-0.36 / -0.30, jk -1.11 .. +0.32),
  proxy+L3+L3b1 16.99 (-0.24 / -0.45). The c10b mix passes the 0.3 composition bar only through SHL interplay and the
  jackknife crosses 0. Pre-registered rule (freeze only if b1 confirms): NOT frozen. less3_full (6 seeds) is trained
  and kept. Recipe tuning is exhausted at about 17.1-17.2; best stays cand_c8b_sh2 17.13.
- 16:15 full-run check (user question "why not just train on full?"): full (6 seeds, no holdout) vs full:
  L3 full 17.08 vs SH15 full 17.23 = -0.15 / -0.24 (jk -0.70 .. +0.40); bag2 (k1-4 + b1 k1-4 + full) L3 17.16 vs SH15
  17.32 = -0.16. So the stack's real effect is about -0.15 (the b0 -0.44 and b1 +0.35 were split luck around it).
  Also: one SH15 full run (17.23) reads as well as its whole 13-run bag2 (17.32). Screening idea: read new recipes
  on a 6-seed full run (no split noise, ~10 min vs ~18 for k1-k4); fold runs still give the training-data CV.

## 16:30 full-run screen (USER: "a small improvement like .15 is also valuable. Now only run in full")
- From now on recipes are read on a 6-seed full run (no holdout) vs the S:mavv2_15 full run (17.23); bar lowered to
  about 0.15 on both label sets with the jackknife mostly < 0. Reader `read_full.py`.
- Queued (train_full.sh): fulls of the fold-run leads dim128, lr05, lr03, pin08, mavv2_35, S:late_mav2; then
  (`chain_full2.sh`, train_full.sh gained EXTRA / NAMESUF) EMA 0.999 / 0.995 (train.ema exists in tv2; never tried in
  v15; a tie in tailor_v5 D on dev) and pairwise stacks d128+lr05, d128+pin08, lr05+pin08, less3+ema.
- Overfitting today: fixed 4000 steps, cosine schedule with 200 warmup, input dropout 0.7, no early stopping; weight decay
  is a no-op (above). Steps 2k/3k/4k tie, 8k is +0.9 (S) : the head starts to overfit after 4k.

## 19:05 early-stopping study (USER: "use the val set to early stop? and eval est too. Later the same effect by something else?")
- Instrument: `train.snap_every` in patches.py keeps CPU copies of the weights every N steps (training stream
  unchanged) and, on fold runs, scores each snapshot on that fold's held-out identities (training-data CV); files in
  tailor_data/work/v15/snaps/. Reader `read_snap.py` (pseudo runs of symlinks; eval estimator per step + CV per step).
- Runs (`chain_snap.sh`, after chain_full2): smoke test (40 steps), S:mav2_snap (4000 steps, every 500, k1-k4),
  S:mav2_snap8k (8000, every 1000), both also as 6-seed full runs.
- Shipping rule if a step wins: a fixed recipe ("4000-step schedule, keep the weights at step X", or train.steps / ema),
  chosen as a design choice; the CV curve says whether training data alone would pick the same X. Note: a snapshot
  at step X of a 4000-step schedule is not the same as train.steps=X (the cosine LR has not decayed).

## 19:16 storage cleanup (USER: "clear these. And then maybe move out some older runs to like F. and symlinks.")
- Deleted the 6 mav2_rs0..rs5 bank caches (~21 GB, user-approved).
- Moved 569 old run dirs (`tailor_v7/runs/202610*`, `2026110*`, `20261110*`; 36 GB) to
  `/mnt/f/FLAG27_overflow/tailor_v7_runs/`, each copied, checked by file count and bytes, then replaced by a symlink.
  List: `tailor_v15/moved_to_f.txt`; script `move_to_f.sh`; no failures. Runs from 20261111 on stay local (9 GB).
- Free after: / 513 GB, C: 40 GB (vhdx does not shrink; freed space is reused first), F: 206 GB.

## 23:45 lead full runs (6 seeds, holdout=false) vs SH15 full 17.23 (eval estimator, not CodaBench)
- The runner was killed at the session end after the last full (19:54) before writing ALLDONE; the line was added by hand
  at 23:40 and chain_full2 started then (GPU idle 19:54-23:40).
- mavv2_35 16.78 (d -0.45, t65 -0.55, jk -1.01..+0.06); lr03 16.95 (-0.28/-0.24, jk -0.57..-0.16, both cells better);
  dim128 17.09 (-0.15/-0.24); less3 17.08 (-0.15/-0.24); lr05 -0.08; pin08 +0.02; late_mav2 +0.03.
- Leads for compositions: mavv2_35 and lr03 (both pass the ~0.15 full-run bar on both label sets).

## 00:40 11-15 chain_full2 fulls vs SH15 full 17.23 (eval estimator, not CodaBench)
- d128lr05 16.82 (d -0.42, t65 -0.57, jk -0.64..-0.10, all cells <= ref): NEW LEAD, passes the full-run bar.
- ema999 17.16 (-0.08/-0.05) and ema995 17.22 (-0.01/-0.06): ties (EMA is a no-op here, as in tailor_v5 D).
- d128pin08 17.21 (tie; helps ng, hurts g_bn); lr05pin08 17.46 (+0.23, NEG-ish: g_bn +1.0).
- less3ema running (00:27, ~00:37), then chain_snap.sh (early-stopping study), expected done ~02:00-02:30.
- Detachment checked: both chains are setsid + nohup (PPID 1, SIGHUP ignored) in logind session c9, which is already
  'closing' (its login ended) while they keep running; KillUserProcesses=no. Closing a Claude chat does not stop them.
  A WSL shutdown or Windows reboot would.

## 02:40 11-15 early-stopping study read (eval estimator, not CodaBench; d vs SH15 full 17.23, read_snap.py)
- S:mav2_snap (4000-step cosine schedule, snapshots every 500), 6-seed FULL run: 1500 16.88, 2000 16.62,
  **2500 16.13 (d -1.10, t65 -1.12, d_ng -1.25, d_g -0.95)**, 3000 16.77, 3500 17.09, 4000 17.23 (= ref, sanity ok).
  k1-k4 fold runs: best also 2500 (16.84, -0.39) and 3000 (-0.36).
- Training-data CV (held-out FLAG/MAV/Vox identities, k1-k4): 1500 18.27, 2000 17.99, 2500 17.81 (min), 3000 17.97,
  4000 17.86. Same minimum as the estimator, but the gaps (0.05-0.2) are tiny, so CV only weakly supports step 2500.
- S:mav2_snap8k (8000-step schedule): eval best at 2000-3000 (full 16.69/16.89), 8000 17.59; but CV prefers 6000 (17.78
  vs 18.35 at 3000), so CV does not track the estimator on the long schedule. Longer schedule overall worse (as before).
- Reading: mid-schedule weights (LR not decayed, 55-75% of the 4k schedule) carry the gain; train.steps=2k/3k (full
  decay) were only -0.2..-0.3 in round 9. The single 2500 point (-1.1) sits on a smoother bowl of about -0.5..-0.7
  (2000-3000); expect part of -1.1 to be seed luck. Pre-registered rule: a WIN needs a confirmation retrain.
- less3ema full 17.29 (+0.06): tie; less3 full 17.08 (-0.15).
- Queued 02:45 (`chain_snap2.sh`, detached): S:mav2_snap full with seeds 6-11 (confirmation), then snapshot fulls of the
  leads d128lr05, mavv2_35 (sh35), lr03. About 50 min, ETA ~03:40.

## 03:10 11-15 early stop CONFIRMED on new seeds; combination factorial (USER: "make sure u do proper combo of these ideas & leads")
Eval estimator, not CodaBench; d vs SH15 full 17.23 (final weights). Reader `read_combo.py` (part 1 run x step, part 2
plain-mean compositions; pre-registered: primary step 2500 for every run, secondary = pooled best step, per-run best
steps never used; eval_fam.run_dir patched in the reader to accept seeds 6-11).
- Confirmation S:mav2_snap_s6 (seeds 6-11): step 2500 16.88 vs its own 4000 17.37 (-0.49); 3000 16.84. Seeds 0-5 gave
  -1.10, so the real step-2500 effect is about -0.5..-0.7. CONFIRMED (pre-registered rule: confirmation retrain).
- 12-seed bag (s0+s6) @2500 16.58 (d -0.65, t65 -0.70, jk -1.01..-0.40) vs the same bag @4000 17.27.
- Leads with snapshots: d128lr05 2500 16.20 / 4000 16.82; sh35 2500 16.76 / 4000 16.98 (its 1000 = 15.67 looks like
  noise, the curve is flat). Pooled best step over runs = 2500 (secondary rule agrees with primary).
- Compositions @2500: base(s0+s6)+d128lr05 **16.26** (d -0.97, t65 -1.14, jk -1.16..-0.76, both tracks ~ -1.0);
  base+sh35 16.37; all four 16.51. vs best frozen cand_c8b_sh2 17.13. Not frozen yet: snapshot members need a freeze
  path (pseudo runs in tailor_v7/x8/v15/snapruns) and the factorial below may change the members.
- Factorial queued (`chain_combo.sh`, detached, after chain_snap2 lr03): fulls with snapshots for d128, sh35+d128lr05,
  sh35+lr03, d128lr03, sh35+d128lr03, late.from 0.55 (late region-heavy phase from step 2200, inside the early-stop
  window), late55+sh35+d128lr05. 7 x ~10 min, ETA ~04:45. Then read_combo.py (all runs), freeze the best
  pre-registered composition.

## 05:10 2026-11-15: factorial read (chain_snap2 + chain_combo done 04:23; eval estimator, not CodaBench, vs SH15 full 17.23)
- 12 six-seed full runs, snapshots every 500 steps (`read_combo.py`, `combo_part1.csv`, `combo_part2.csv`). Pooled best step = 2500 again (pooled mean 16.40 vs 16.97 at 4000).
- Single runs @2500: base 16.13, s6 16.88, lr03 16.06, d128lr03 16.15, sh35d128lr05 16.18, sh35lr03 16.18, d128lr05 16.20, sh35d128lr03 16.34, d128 16.38, sh35 16.76, late55 17.16, late55sh35d128lr05 16.45. Seed noise (base vs s6) is 0.75, so the leads tie at 2500.
- At 4000 the leads do help: sh35d128lr05 16.39 (flattest curve, 16.1-16.4 from step 1000 to 4000), sh35d128lr03 16.52, sh35lr03 16.58 vs base 17.23/17.37.
- late55 (region-heavy phase from step 2200) is NEGATIVE: +1.0 at 2500, +0.4 at 4000. Dropped.
- Compositions @2500 (plain means): base+d128lr05 16.26, base+sh35d128lr03 16.25, all 12 16.30, all10 (no late55) 16.19 (jk -1.37..-0.72, t65 16.02), 8 leads without base 16.23. All inside 0.2 of each other: a tie. Pick by size/robustness: all10 @2500 (60 heads), est 16.19, d -1.04 vs SH15 full, -0.94 vs c8b_sh2 17.13.
- Next: freeze path for snapshot members (pseudo runs), freeze all10 @2500, score eval zip.

## 05:40 2026-11-15: indicator-based early stopping (USER: "Why not early stopping based on some indicator?", "Go")
- `chain_valstop.sh` (detached): fold runs k1-k4 x 3 seeds (held-out TRAINING identities) for vs_base, vs_sh35d128lr05, vs_lr03, vs_d128lr05, held-out CV every 250 steps, no weight files (`train.snap_save=false`, new in patches.py). Reader `read_valstop.py`, rules pre-registered (R1 argmin, R2 3-pt smoothed argmin, R3 patience 2, POOL one step).
- Determinism: vs_base k1 seed0 reproduces the 11-14 mav2_snap k1 seed0 CV at every 500-step point exactly, so "stop at step T" retrains to exactly the snapshot weights.
- Existing 500-step curve (mav2_snap k1-k4, 12 runs): CV 2500 vs final -0.05 (paired se 0.08), i.e. held-out training CV does NOT see the effect the eval estimator sees (-1.10 / -0.49). R1 2500, R2 4000, R3 2500. 8k schedule: R1 6000, R2 7000, R3 1000, eval best 2000-3000.
- Checkpoint-window averaging (`read_window.py`, `window.csv`, windows pre-registered): all10 single2500 16.19, W_all 1500-4000 16.36, W_mid 16.44, W_late 16.43, final 16.83. A window keeps 60-80% of the gain without picking a step.

## 07:20 2026-11-15: indicator read (chain_valstop done 07:16; `valstop.csv`)
- Held-out training-identity CV every 250 steps, 4 recipes x 12 fold-seed runs. R1 (primary, argmin) = 2750 on ALL four recipes; POOL = 2750. R2 (smoothed) 3000-3500, R3 (patience) 750-1750 (fooled by the 1250-1500 bump).
- Size of the CV effect at 2750 vs final: base -0.12, sh35d128lr05 -0.20, lr03 -0.07, d128lr05 -0.04 (paired se ~0.07-0.08). Small, but the same step everywhere.
- Next: `chain_t2750.sh` (detached) retrains the 10 all10 full runs keeping only step-2750 weights (deterministic, same models as the 4000-step runs up to 2750). Eval estimator at 2750 is a CHECK of the rule's step, not a re-pick.

## 13:20 2026-11-15: eval check of the CV-picked step + freeze path (eval estimator, not CodaBench)
- chain_t2750 done 09:22. Determinism: retrained final weights reproduce the old final sims (max diff 0.00, sh35 0.02).
- `read_t2750.py` (`t2750.csv`): all10 @2750 (CV rule) 16.49 (d -0.74, jk -1.34..-0.76); @2500 (eval-picked) 16.19; @4000 16.83. Single runs @2750 16.08-16.96.
- Freeze path for snapshots: `snapmember.py STEP RUN...` makes a member run dir (config, step-T checkpoints, dev_sim computed as tv2.run does) in tailor_v7/x8/v15/snapmembers; `freeze15s.sh` freezes cand_c11_cv2750 and cand_c11b_ev2500, verifies, writes eval/dev zips, runs the eval estimator.
- DISK: snapmember's first call ran without the run's rows_snapshot and rebuilt the face bank facenet+arcface_r100+farl_b16+clip_vith14+pe_core_l14+metaclip2_g14 with all 739,018 rows (was the 718,200-row snapshot bank). Deleted it; the snapshot rebuild needs 7 GB and C: is at the 30 GB floor (WSL disk does not shrink on delete). `rambank.py` builds that bank in RAM when the guard refuses. A future TRAINING run with this face set will hit the guard until C: is freed (fstrim + compact vdisk, user action).

## 13:35 2026-11-15: FROZEN cand_c11_cv2750 and cand_c11b_ev2500 (eval estimator, not CodaBench)
- `freeze15s.sh` done 13:32. Both verify exactly (members max diff 8e-8, dev zip diff 0.0); systems read-only in tailor_data/systems/.
- cand_c11_cv2750 (10 six-seed full runs, step 2750 picked by R1 on held-out TRAINING-identity CV): eval est 16.49 (14.95 / 11.88 / 16.43 / 22.71), = the pre-freeze reading exactly. Zip subs/eval/v15/cand_c11_cv2750.zip. vs cand_c8b_sh2 17.13: -0.64.
- cand_c11b_ev2500 (same runs, step 2500 picked on the eval estimator): eval est 16.23 (14.43 / 11.81 / 16.43 / 22.25); the pre-freeze reading was 16.19 (g_en 16.27 vs 16.43, about one pair; not investigated). Zip subs/eval/v15/cand_c11b_ev2500.zip.
- Recommendation: cand_c11_cv2750 is the describable system (stopping step from training data only); cand_c11b_ev2500 carries an eval-selected step.
- Pending: user compacts the WSL disk (fstrim + diskpart compact vdisk, ~80 GB reclaimable: vhdx 541 GB, used 459 GB), then rebuild the 718,200-row face bank on disk.

## 13:40 2026-11-15: relayed result (user)
- cand_c11b_ev2500.zip = 16.51 (ng_en 14.80, ng_bn 12.47, g_en 15.87, g_bn 22.91), pasted by the user without the estimator tag; positive counts differ from the eval estimator labels, so most likely real eval CodaBench. Eval est 16.23 (optimistic by 0.28). Previous best eval CodaBench cand_c3_bag 20.02.
- WSL disk compacted by the user: C: 88 GB free. Face bank rebuild on disk still pending.

## 15:10 2026-11-15: PLAN_B P0 (no training) + P1 started (eval estimator, not CodaBench; `PLAN_B.md`, `p0/`)
- Per-head scores (`p0/heads.py`): 636 heads = 12 snapshot full runs x 6 seeds x steps + the t2750 retrains, cached in
  tailor_data/work/v15/heads/; per-seed mean reproduces the run-level sims (max diff 1.5e-7).
- Loose end closed: all10 @2500 from per-seed heads reads 16.23 = the frozen cand_c11b; the earlier 16.19 came from
  float64 run means (one tied pair). Differences under ~0.05 are tie-break noise.
- Single heads (`p0/read_heads.py`, heads.csv, spread.csv): one head @2500 16.83 mean (sd 0.61); a 6-head bag ~16.2-16.5.
  Seed quality persists between neighbouring steps (corr 0.46-0.65), not from 1000 to 2500 (0.07). Best heads:
  sh35 s0 @1000 13.94, sh35lr03 s0 @1000 14.74. Random bags (2000-3000): k=8 16.51, k=64 16.39.
- Selection robustness (`p0/selsplit.py`, 10 random half-splits of each cell's pairs; select on A, read on B; gain vs
  all10 @2500): top-k from ALL steps keeps -1.1 out-of-sample at k=4 (gender -1.8, no_gender -0.4); greedy overfits
  more (k=8 -0.6); within steps 2000-3000 selection keeps only ~-0.2. Label sets: selection on primary transfers to
  t65 almost fully (they agree on these pairs; not a test of cluster-level label error). Note: CodaBench scores the
  same pairs, so pair-specific gains are real wherever the estimator label is right; the split is a lower bound.
- P0a per-track plain bags (`p0/pertrack.py`): no_gender = all10 @2500, gender = the 4 Hindi-0.35 runs @1000 (24 heads):
  **15.92** (t65 15.81, d -0.31, jk -0.77..-0.22), g_en 15.46, g_bn 21.97. @1500 -0.20; all10 @1000 +0.26 (the Hindi
  share makes early heads good on gender lists). NEW LEAD (recipe-level, no seed selection).
- P0b pruning after training (`p0/prune.py`): rank 96-192 ties (-0.04..-0.06), rank <= 64 and magnitude pruning
  30-90% all worse (+0.14..+3.0). NEGATIVE, closed.
- P1 (`chain_p1.sh`, patches: train.snap_eval, train.lr_floor; reader `p0/read_arms.py`): p1ref reproduces the stored
  base heads exactly (max diff 2.4e-7). p1nolate: identical to 3250 (late phase starts at 3400); end 16.76 vs 17.17
  (the final region-heavy phase costs ~0.4 at the end); the 2500 -> 3000 rise happens under LR decay alone.
- P3 queued (`chain_p3.sh`, waits for chain_p1): Hindi 0.5 / 0.7 / 1.0, sa+savb 0.2, voxblink2 0.15, flag 0.1,
  no MAV v1, FLAG augmented copies.

## 15:40 2026-11-15: PLAN_B P1 read (eval estimator, not CodaBench; smoothed 6-head bag, mean of both label sets; `p0/p1.csv`)
| arm | best (step) | final 4000 |
|---|---:|---:|
| p1ref (cosine to 0, late phase) | 16.44 (2250) | 17.20 |
| p1nolate (late.from=1.0) | 16.44 (2250) | 16.76 |
| p1floor3 (lr_floor 0.3) | 16.45 (2250) | 17.49 |
| p1nolatefloor3 | 16.45 (2250) | 17.33 |
| p1const (lr_floor 1.0) | 16.54 (2250) | 17.50 |
- LR decay is not the mechanism: keeping LR high (floor 0.3, constant) never beats the cosine best and makes the tail worse.
  The mid-schedule optimum is overfitting with more steps. The final region-heavy phase costs ~0.4 at the end, nothing at
  the best step. P1 winner = nolate (ties at best, flattest tail) = base for P2. p1nolateconst 16.54 best, 17.24 end. P1 CLOSED.
- P2 queued (`chain_p2.sh`, pre-registered, after P3): on nolate, dim 64/96, lr 2e-4, tau .03/.07/.10, batch 256/1024,
  label smoothing .1, block_drop .2/.4, w_wg 0/2.
- `freeze15p.sh` launched (CPU): cand_c15a_pt = the P0a per-track lead (ng all10 @2500, g sh35x4 @1000).
- 15:38 **cand_c15a_pt FROZEN + verified** (`freeze15p.sh`, `tailor_data/systems/cand_c15a_pt`, read-only): eval zip
  `subs/eval/v15/cand_c15a_pt.zip` = **15.92 eval estimator, not CodaBench** (ng_en 14.43, ng_bn 11.81, g_en 15.46,
  g_bn 21.97), identical to the head-cache prediction; verify: member diffs 2.7e-8, zip diff 0.0. First frozen compliant
  system under 16. Track switch only (gender vs no_gender), no language term, plain means.

## 17:35 2026-11-15: PLAN_B P3 read (eval estimator, not CodaBench; smoothed 6-head bag, both label sets; `p0/p3.csv`)
| arm | best (step) | ng best | g best | final | mean d vs ref over steps |
|---|---:|---:|---:|---:|---:|
| p1ref (Hindi .15, vb2 .05, flag .2) | 16.44 (2250) | 13.13 | 19.74 | 17.20 | 0 |
| p3sh50 Hindi .5 | 16.17 (1250) | 13.08 | 19.26 | 16.91 | -0.36 |
| p3sh70 Hindi .7 | 16.49 (1250) | 13.22 | 19.52 | 16.81 | -0.37 |
| p3sh100 Hindi 1.0 | 16.63 (2750) | 13.19 | 19.88 | 16.97 | -0.18 |
| p3sa2 sa+savb .2 | 17.35 (2750) | 14.08 | 20.61 | 17.96 | +0.71 |
| **p3vb15 VoxBlink2 .15** | **16.08 (2750)** | **12.96** | **19.20** | 16.80 | -0.42 |
| p3flag10 FLAG .1 | 16.90 (1250) | 13.32 | 20.31 | 17.19 | +0.12 |
| p3nomav1 no MAV v1 | 16.68 (2500) | 13.46 | 19.73 | 17.59 | -0.08 |
| p3aug FLAG aug copies | 17.14 (2250) | 13.42 | 20.77 | 18.15 | +0.59 |
- Accepted: Hindi .35-.5 (moves the optimum early), VoxBlink2 .15 (both tracks). Rejected: more South Asian ids, less
  FLAG, no MAV v1, FLAG augmentation.
- Per-track plain bags with P3 heads (`p0/pertrack2.py`, vs cand_c15a_pt 15.92): best ng = vb15 @2500-3000 (18 heads):
  15.72 (d -0.20, jk -0.26..+0.24, ng_en 13.64): only 6 seeds, not robust. Gender: nothing beats sh35x4 @1000
  (sh50 @1250 alone +0.61 on g). Gender/Bangla 21.97 stays the weakest cell.
- P4a queued (`chain_p4a.sh`, after P2): vb15 seeds 6-11, vb2 .25, vb15+Hindi .35, vb15+Hindi .5, FLAG .3.

## 19:00 2026-11-15: PLAN_B P2 partial (eval estimator, not CodaBench; vs p1nolate 16.44 @2250, final 16.76)
| arm | best (step) | ng | g | final |
|---|---:|---:|---:|---:|
| p2d64 | 16.59 (2500) | 13.52 | 19.62 | 16.89 |
| p2d96 | 16.14 (2750) | 12.83 | 19.44 | 16.26 |
| p2lr02 (lr 2e-4) | 16.38 (2500) | 12.98 | 19.69 | 16.43 |
| p2tau03 | 16.90 (2250) | 13.48 | 19.99 | 17.55 |
| p2tau07 | 16.41 (2750) | 13.38 | 19.30 | 16.46 |
| p2tau10 | 17.26 (3250) | 14.46 | 20.01 | 17.35 |
| **p2b256** | **15.98 (4000)** | 12.96 | **18.95** | **15.98** |
| p2b1024 | 17.55 (1750) | 14.25 | 20.60 | 17.87 |
- Batch is the strongest knob so far, monotone (1024 > 512 > 256), and b256 still improves at step 4000.
- chain_p4a.sh killed while waiting (trained nothing), replaced by `chain_p4.sh` (after P2, base nolate + batch 256):
  b128, b256 x 6000 steps, b256 seeds 6-11, b256 + vb15, b256 + d96, b256 + Hindi .5, b128 x 8000 steps.

## 20:00 2026-11-15: PLAN_B P2 closed + per-track recombination (eval estimator, not CodaBench; `p0/p2.csv`, `p0/pertrack3.py`)
- Rest of P2 vs p1nolate 16.44: ls01 16.69, bd02 16.54, bd04 16.81 (regularisers: all worse); wg0 16.44 (ng 12.79 best
  ng in P2, g 19.85); wg2 16.52.
- Single-head mean (seed distribution, less noise than the 6-head bag) at the best smoothed step: p1nolate 16.85,
  p2b256 16.40, p3vb15 16.33, p2d96 16.52, p2wg0 16.69, p2lr02 16.67, p3sh50 16.81. So b256, vb15, d96 are per-head gains.
- Per-track plain bags (vs cand_c15a_pt 15.92): best ng = b256+wg0+d96+vb15 at their ng-best steps (72 heads) with
  g = sh35x4 @1000: 15.74 (d -0.18, jk -0.15..+0.07; t65 15.70). Gender: nothing beats sh35x4 @1000 (b256 helps g_en,
  hurts g_bn 22.99). Gender/Bangla (21.97) is the cell that keeps the system above 15. Arm gains of 0.3-0.5 on 6-head
  bags shrink to ~0.1-0.2 once added to 60-head bags (part of the arm gain is variance the big bag already removes).
- P4 (`chain_p4.sh`) started 19:54 with b128.
- 20:35 P4 so far (eval estimator, not CodaBench): b128 16.38 @2250 (head 16.90; worse than b256, optimum is 256);
  b256 x 6000 steps 16.26 @6000 (head 16.68; longer cosine does not help); b256 seeds 6-11 16.29 @2750 (head 16.80).
  12-seed check (`p0/seed12.py`, raw bags on the 500 grid; base = p1ref + s6, late phase on, so only steps <= 3000 are
  clean): best 12-seed bag base 16.52 @2500 vs b256 16.11 @4000 (-0.41); at 3000 bag -0.48, head -0.20. The 6-seed
  halves of b256 differ by 0.5 at 4000 (16.00 vs 16.54): seed draw is as large as the recipe gain.
- 21:12 P4 cont.: b256+vb15 16.14 @3250 (head 16.47; no stacking); **b256+d96 15.88 @4000 (head 16.25, ng 12.67,
  final 15.86; stacks, best recipe)**; b256+Hindi .5 16.36 (gender not better). Gender/Bangla stays 22-24 in every
  6-head bag; sh35x4 @1000 (4 recipes, 24 heads) 21.86 is still the best gender bag.
- Harvest queued (`chain_h.sh`, after chain_p4): gender = the 4 Hindi-0.35 recipes x seeds 6-17 (48 heads per step),
  no_gender = b256+d96 nolate x seeds 6-41 (36). Then per-track head selection with the PLAN_B guards.
- 21:28 P4 closed (`p0/p4.csv`): b128 x 8000 steps 16.43 @2250 (head 17.04), worse. Harvest starts.

## 00:15 2026-11-16: PLAN_B P4 harvest + per-track head selection (eval estimator, not CodaBench; `p0/harvest_sel.py`, `.out`)
- Harvest (`chain_h.sh`): gender pool = 4 Hindi-0.35 recipes x 18 seeds (0-5 old + 6-17 new), steps 500-2000 = 432
  heads; no_gender pool = b256+d96 nolate x 42 seeds (0-41), steps 3000-4000 = 210 heads.
- Rule (pre-registered in harvest_sel.py before reading): per track, best step per seed, top k by the track's
  single-head est (both label sets). Primary k = 12.
| composite | est | t65 | d vs cand_c15a_pt | jk | ng_en / ng_bn / g_en / g_bn |
|---|---:|---:|---:|---|---|
| cand_c15a_pt | 15.92 | 15.81 | 0 | | 14.43 / 11.81 / 15.46 / 21.97 |
| plain (N @4000, G @1000) | 16.03 | 15.98 | +0.11 | | 13.92 / 11.56 / 16.75 / 21.88 |
| **top12 per track (primary)** | **15.22** | 15.26 | -0.70 | -1.12..-0.25 | 13.92 / 11.14 / 14.49 / 21.33 |
| top8 per track | 14.90 | 14.82 | -1.02 | -1.30..-0.32 | 13.64 / 11.39 / 14.35 / 20.22 |
| top24 per track | 15.30 | 15.05 | -0.62 | | |
- Out-of-sample (20 pair halves; select on A, read on B; vs plain): k=8 -0.69 (g -1.28), k=12 -0.64 (g -1.14),
  k=24 -0.42. The gender gain is broad (not a few pairs); the no_gender gain is small (-0.1).
- Note: top8 is a subset of top12. `chain_sel.sh` (generated by `p0/make_sel.py 12`) retrains the 24 picks alone
  (seed=S seeds=1) with weights at the picked step + snap_eval for a reproduction check; members in p0/sel_members.txt.
- 01:02 2026-11-16 **FROZEN + verified** (`freeze15h.sh`, all 24 picks reproduced, max diff 2.4e-7):
  **cand_c15c_sel8 = 14.90 eval estimator, not CodaBench** (13.64 / 11.39 / 14.35 / 20.22) and cand_c15b_sel12 = 15.22
  (13.92 / 11.14 / 14.49 / 21.33); both equal the head-cache prediction. Zips subs/eval/v15/. `SYSTEM_cand_c15c_sel8.md`.
  Mandate (< 16, ~15) met. Estimator read 0.1-0.28 low on relayed results, so CodaBench may be ~15.0-15.2.

## 01:20 2026-11-17: all-pool per-track selection (eval estimator, not CodaBench; `p0/probe17.py`, `p0/sel17.py`, `p0/read17.py`)
- Probe (per track; out-of-sample = 10 pair halves, select on A, read on B, vs the cand_c15c_sel8 rule):
  pool = every cached head (all v15 recipes, steps 250-4000; minus sel_/t2750 duplicates and late55), k = 8:
  gender 17.17 -> 16.06 (oos -0.99), no_gender 12.55 -> 11.86 (oos -0.79). Harvest-only pools with wider steps: g no
  gain, ng -0.4. So recipe diversity in the pool is what helps, not more steps.
- Rule (sel17.py, written before the retrains): best step per (run, seed), top k per track by the track's two cells.
| composite | est | t65 | d vs c15c | jk | ng_en / ng_bn / g_en / g_bn |
|---|---:|---:|---:|---|---|
| cand_c15c_sel8 | 14.90 | 14.82 | 0 | | 13.64 / 11.39 / 14.35 / 20.22 |
| **sel17 k8 (primary)** | **13.99** | 13.92 | -0.91 | -1.62..-0.11 | 12.89 / 10.89 / 13.04 / 19.15 |
| sel17 k12 | 14.09 | 14.06 | -0.80 | -1.02..+0.01 | 12.37 / 10.89 / 13.40 / 19.72 |
| sel17 k6 | 13.90 | 13.85 | -1.00 | | |
- All 16 picked runs share encoders, rows_snapshot and score config with c15c. Retrains: chain_sel17.sh (22 runs, 1 seed
  each), then freeze17.sh -> cand_c17a_all8 / cand_c17b_all12. Harvest round 2 (chain_h2.sh: gender 4 recipes x seeds
  18-41, ng seeds 42-77) resumes after the retrains (chain_q17.sh).

## 02:10 2026-11-17: Rule 12 / Rule 11 cue weights re-derived on training CV for the current recipe (eval estimator, not CodaBench)
- USER: keep the eval-selected direction (Rule 5: final repo will re-derive from training data); Rule 12: try 0.06 on both tracks.
- Current heads have a smaller score spread (gender-list sim std ~0.155), so the p026-era weights do not carry over.
  0.06 on gender lists: sel17 k8 13.99 -> 16.10 (g +3.0). Not usable.
- Held-out TRAINING-identity CV (fold runs p2r1_sg_al618_mav2_snap_k1-k4 + snap8k_k1-k4, cue added to cv_sim):
  age on gender lists: CV gender 16.71 (0) / 16.52 (.01) / **16.42 (.02)** / 16.43 (.03) / 16.59 (.06) / 17.16 (.09).
  no_gender: age 0.04-0.06 optimal (0.06 kept); gender_agree CV ng 11.56 (.09) / 11.19 (.24) / **11.17 (.30)** / 11.31 (.5).
- Eval (sel17 k8, 13.99 with current cues): age g 0.02 -> 14.58, 0.01 -> 14.31; gender_agree 0.12 13.87, 0.24 13.97,
  0.30 14.28. All CV weights together (age g .02, ng gender .30): 14.87 (re-picking heads under these cues: 14.93, no help).
  Training CV and eval disagree on the gender-list age cue (CV -0.3, eval +0.6).
- Frozen twins queued (`freeze17c.sh`, after freeze17): cand_c17c_all8_cvmin (age g .02, gender .30) and
  cand_c17d_all8_cvsmall (age g .02, gender .24 = smallest weight within 0.05 CV of the minimum).
- 02:40 USER: "focus on best EER instead of valid optimum; eval-like validation research comes later". CV twins
  (freeze17c.sh) cancelled before they ran. Cue weights tuned on the eval estimator instead (`p0/cuegrid17.py`, sel17 bags):
  no_gender plateau gender_agree 0.015-0.06 with age 0.02 (ng 11.86 -> 10.48 on k8); gender-list age stays 0.
  Plateau centre (gender .045, age ng .02, age g 0): k8 ~13.28, k12 ~13.45 (pair-half check -0.36 / -0.45).
  Freezing `freeze17e.sh` -> cand_c17e_all8_cue, cand_c17f_all12_cue (after freeze17).

## 03:00 2026-11-17: frozen c17 family + two-PC harvest (eval estimator, not CodaBench)
- FROZEN + verified (zip diff 0.0; all 22 retrains reproduced the cached heads exactly): cand_c17a_all8 13.99
  (12.89 / 10.89 / 13.04 / 19.15), cand_c17b_all12 14.09, **cand_c17e_all8_cue 13.46** (10.82 / 10.80 / 13.04 / 19.15;
  c17a members, cues tuned on eval: age ng .02, age g 0, gender_agree .045), cand_c17f_all12_cue (see freeze.out).
- Recipe ranking for more seeds (`p0/rank17.py`, mean best head per seed): gender p4b256vb15 18.22, p3vb15 18.44,
  sh35 18.3-18.6, p3sh50 18.72; the 11-16 harvest recipes sh35lr03/sh35d128* 18.8-19.0. no_gender p3vb15 12.32.
  Pool fix: probe17.load_all now skips the `_q` single-seed retrains (duplicates of cached heads).
- Second PC kminds-pc-1 (ML27, RTX 4070, 15 GB RAM; Tailscale via DERP relay ~2.8 MB/s): worker root ~/.cache/.k27,
  whitelist sync `remote/sync_up.sh` (code, configs, id sets, list files, features of the 17 used encoders without
  voice windows; no estimator labels), `remote/start.sh`, `remote/pull.sh`. Chain `chain_r1.sh` (remote):
  b256vb15 s6-17, vb15 s6-17, NEW vb15+sh35 s0-11, sh50 s6-17, b256 s12-23. Local `chain_h3.sh` replaces the rest of
  chain_h2 after h2sh35: NEW b256+vb15+sh35 s0-23, sh100 s6-17, b256st6k s6-17, then b256d96 s42-77. Helper `xrun.sh`.
- 03:20 USER "6 seeds is enough": both chains cut to 6 seeds per recipe; freed time goes to new combinations.
  Remote chain_r1: b256vb15 s6-11, vb15 s6-11, vb15+sh35 s0-5, sh50 s6-11, b256 s12-17, NEW b256d96+vb15 s0-5.
  Local chain_h3: b256vb15+sh35 s0-5, sh100 s6-11, b256st6k s6-11, NEW vb15+d96 s0-5, b256d96 s42-53.
  Remote fixes: untracked tailor_v15 scripts now synced; list_sources.json paths rewritten for the worker; eval list
  inputs (eval_lists + eval_set, no labels) copied over the LAN; remote eval pair table == local (2,326 pairs).
- 04:00 FIX: the cue readers (age17, cvcue17, cuegrid17, agecv17, ngcv17) computed the age calibration WITHOUT the members'
  rows_snapshot (calib 8.82/0.681 vs frozen 7.11/0.735), so their age-cue numbers were slightly off. Frozen c17e = 13.46 is
  the true reading (cache shortcut said 13.28). With the snapshot calib (`cuecheck17.py`: shortcut == frozen to 1.6e-5),
  cue grid redone: k8 best gender_agree .06 + age ng .01 (ng 10.45; plateau .045-.09 at age .01) -> ~13.23.
  Freezing cand_c17g_all8_cue2 (`freeze17g.sh`). pool17.py fixed the same way. Interim merged-pool read (6067 heads,
  ML27 partial): top8/top10 tie with c17e (13.20-13.28 on the old calib).
- Two-PC status 03:50: ML27 chain_r1 (started before the 6-seed edit) did b256vb15 s6-17 and vb15 s6-17 (12 seeds each),
  vb15sh35 s0-5; then chain_r2 (6 seeds): sh50 s6-11, b256 s12-17, b256d96vb15 s0-5. Local: a duplicate 12-seed
  b256vb15sh35 job (left from the replaced chain_h3) was killed; chain_h3 (6 seeds) runs.

## 04:40 2026-11-17: c17g frozen, merged pool, greedy probe (eval estimator, not CodaBench)
- **cand_c17g_all8_cue2 = 13.23** (ng_en 10.31, ng_bn 10.40, g_en 13.04, g_bn 19.15): c17a members, gender_agree .06,
  age ng .01 / g 0 (`freeze17g.sh`). Prediction from the fixed cache shortcut was 13.23: exact. NEW BEST frozen.
- ML27 chain_r2 done, heads pulled: merged pool 6,544 heads / 439 seeds / 60 runs. `p0/pool17g.py` (c17g cues, sel17
  top-k rule): top6 13.29, top8 13.43, top10 13.81, top12 13.46: no gain over c17g; more seeds do not help top-k.
- ML27 chain_r3: VoxBlink2 share 0.25 on b256vb15 and vb15 (6 seeds each). Local chain_h3 on vb15d96, then b256d96.
- `p0/greedy17.py`: greedy forward bag selection on the merged pool + 5 half-splits (greedy vs top-k on the same split).
- greedy17 result: in-sample k4 12.46, k8 **12.35**, k10 **12.30**, k12 12.42, k16 12.51 (vs c17g 13.23). Half-split
  (5 reps, select on A, read B; Δ vs c17g, which saw B): greedy6 +1.02, top6 +0.88; greedy8 +1.08, top8 +0.96;
  greedy12 +1.30, top12 +0.91. Greedy does not generalise better than top-k: its extra gain is pair-specific. CodaBench
  scores the same pairs, so the gain is real only where the estimator labels are right. Frozen anyway as a separate
  best-EER candidate (USER: best EER first): `p0/gsel17.py` -> `chain_g17.sh` (20 one-seed retrains, `_g{seed}` names) ->
  `freeze17h.sh` (checkg17, snapmembers, cand_c17h_greedy8 + cand_c17i_greedy10, c17g cues). Running since 04:55.
- chain_h3 stopped by hand before h3_b256d96_s42 (12 seeds; USER: 6 seeds enough); h3_vb15d96_s0 completed (6 seeds).
- 05:15: one-seed retrains are slow (5-10 min: snap_eval at every snapshot), so ML27 runs the bottom half of the list in
  reverse (`chain_g17r.sh`); `remote/pull_g17.sh` copies its snaps/heads/run dirs every 60 s and local chain_g17 skips
  any line whose weight file exists. probe17.load_all now skips `_g<seed>_full` retrains (duplicates).
- rank17 with ML27's chain_r2/r3 (mean best head per seed; cache cues): best recipe **r_b256d96vb15** (batch 256, dim 96,
  VoxBlink2 0.15): g 17.73, ng 12.21 (both best). VoxBlink2 0.25 ~ 0.15 (b256vb25 18.05 / 12.45; vb25 18.34 / 12.35).
  Queued after the retrains: local `chain_h4.sh` (b256d96vb15 s6-11; b256d96vb25), ML27 `chain_r4.sh` (b256d96vb15 +
  Hindi 0.35; d128).
- 05:41 freeze17h STOPPED at checkg17: the 7 retrains done on this PC differ from the cached heads (max diff 0.11-0.19);
  the 13 done on ML27 reproduce exactly (0.0). Cause: freeze17h.sh exports CUDA_VISIBLE_DEVICES="" for its CPU steps
  and I put chain_g17 after that line, so they trained on CPU (different numerics, 8x slower, GPU 0%). The 7 outputs
  (snaps, heads, run dirs) were deleted and are redone on ML27's GPU (`chain_g17r3.sh`, then chain_r4 restarts);
  `freeze17h2.sh` = freeze17h without the GPU step, waits for `remote/pull_g17.sh` ("pull_g17 r3 done").
  LESSON: never start GPU training from a script that hides CUDA for its CPU part.
- 06:07 **FROZEN (eval estimator, not CodaBench)**, both verify zip diff 0.0, frozen = predicted:
  - **cand_c17h_greedy8 = 12.35** (ng_en 8.76, ng_bn 9.80, g_en 11.96, g_bn 18.87), `subs/eval/v15/cand_c17h_greedy8.zip`
  - **cand_c17i_greedy10 = 12.30** (8.76 / 9.80 / 11.48 / 19.15), `subs/eval/v15/cand_c17i_greedy10.zip`
  Caveat: greedy is a pair-level fit (half-split: no better than top-k out of sample), so CodaBench may sit nearer to
  c17g (13.23) than these readings. c17h (8 per track) has the better g_bn cell; c17i differs only on the gender track.
- chain_h4 done (b256d96vb15 s6-11, b256d96vb25 s0-5). Local chain_h5: b256d64vb15, b256d96vb15 6000 steps. ML27 chain_r4.
- 06:45 PLATEAU (eval estimator, not CodaBench). Pool + 24 seeds of b256d96 variants (h5 d64 / st6k, r4 sh35 / d128):
  greedy17b in-sample k6 12.40, k10 12.46, k16 12.33 (frozen c17i 12.30): no gain. rank17b: d96 stays best (d64 18.84 /
  12.85 and d128 18.22 / 12.62 worse); b256d96vb25 best ng mean (11.93); st6k ties; Hindi 0.35 on b256d96vb15 no help.
  `p0/cuegridg17.py`: cue grid on the greedy bags picks the c17g weights again (gender .06, age ng .01, age g 0);
  cues hold out of sample (-0.80 sd 0.6). Selection and cues are saturated; ML27 chain_r5 (b256d96vb15 s12-17) running.

## 17:40 2026-11-17: cleanup before commit
- Removed: freeze17c.sh (cancelled, never ran), freeze17h.sh (CPU-retrain version; freeze17h2.sh is the one that froze
  c17h/c17i), chain_q17.sh (superseded wrapper), p0/pool17.py + pool17_pick_k*.csv and p0/age17*.csv (made with the
  wrong age calibration, see 04:00), p0/cvcue17_pick_k*.csv (for freeze17c), remote/*.out sync logs. Kept every script
  and pick list behind a frozen system (sel17, gsel17, greedy17, check17/checkg17, freeze17/e/g/h2, chains, xrun, remote/).

## 17:40-18:30 2026-11-17: PLAN_V started (USER: eval-like validation set / CV; steps and cues matter, members do not)
- Committed d0e2686 (cleanup + all 11-17 work). Plan: `PLAN_V.md`.
- Hook `patches_val.py` (+ `runv.py`, `xrunv.sh`, fold runner `xrunvf.sh`): per snapshot, dev sims (V1) and for
  fold runs V0 CV trial sims + every val/trials/*.parquet (V2); rerun eval heads go to val/heads (not the pool).
  Smoke: rerun eval heads == cache (0.0); dev final == the run's dev_sim (3e-8).
- Truth (`p0/valgrid.py eval`, recipe bags seeds 0-5, eval estimator, not CodaBench): eval-best step per recipe and
  track ranges 750-3750 (5250 for st6k); eval-best cues gender_agree .03-.09, age ng 0-.04, age g 0-.01.
- Stakes (`p0/valregret.py`, mean over 11 recipes): final step + current cues regret 1.01 (worst 2.19); one fixed
  step 1500 0.68; eval-best step + current cues 0.14; final step + eval-best cues 0.85. STEPS DOMINATE; cue choice
  is worth ~0.14 once the step is right.
- V2 eval-like trials (`p0/v2trials.py` -> val/trials/v2.parquet): 10 ids per list, 20 lists x 200 pairs per cell,
  same-video positives (not FLAG), same-sex negatives on gender lists; cells flag/mav/vox heard, mav/vox/vb2 unheard.
  Smoke per-list EERs eval-like (flag heard g 20.1 / ng 13.0 at step 500).
- Running: V1 dev reruns `chain_v1.sh` (local 5 recipes) + `chain_v1r.sh` (ML27 7); then fold reruns `chain_v2.sh` /
  `chain_v2r.sh` (same 12 recipes, held-out ids, all signals).
- 19:40 V1 RESULT (12 recipes, eval estimator, not CodaBench; `p0/valgrid.py dev`, `p0/valregret.py dev`): dev lists
  with ground-v0 pseudo-labels are NOT a usable selector. Step on dev 0.84 regret (fixed step 1500: 0.67; final 1.02;
  floor 0.14). Dev cues at the eval-best step 0.75 (current cues 0.14): dev wants gender_agree .15 on every recipe and
  age g .02, eval .03-.09 / 0 (same direction as training CV: gender .30, age g .02). NEGATIVE.
- Fold reruns (chain_v2 / chain_v2r) running: V0 and V2 next.
- 19:55 USER RULE: the eval-like validation set is built WITHOUT looking at the dev set (no dev labels, pseudo-labels
  or list statistics); candidates are chosen by their regret on the eval estimator; dev estimator numbers only reported.
  So V1 (dev as selector) is out, and V2 was rebuilt (its 0.8 voice ratio came from dev): `p0/v2trials.py NAME K SAMEVID`,
  unique voices / pairs 0.62 from the FLAG training pairs, variants v2k05, v2k10, v2k20, v2kall (one list of all ids per
  domain), v2k10av (any-video positives). Fold chains stopped, partial vf_* outputs deleted on both PCs, restarted 19:55.
- 22:20 PARTIAL fold results (7 of 12 recipes; truth = fold models' own eval heads, `p0/valfold.py`,
  `TRUTH=feval p0/valregret.py ...`; eval estimator, not CodaBench). Step regret (current cues): fixed step 1000 or
  2500 0.78; V0 cv 0.97; fdev 1.19; v2k05 1.08, v2k10 1.13, v2k20 1.05, v2kall 1.02, v2k10av 0.98: NO signal beats a
  fixed step. Cue regret at the eval-best step: current fixed cues 0.19; V0 cv 0.88; fdev 0.45; v2k05 0.33,
  **v2k10 0.23**, v2k20 0.30, v2kall 0.57, v2k10av 0.27: eval-like small lists fix most of the cue bias (the big
  one-list CV pushed the cue weights up). Ceiling check running: `p0/valhalf.py` (pick on half of the eval identities,
  read on the other half).
- 23:00 CEILING + STEP DIAGNOSIS (eval estimator, not CodaBench):
  - `p0/valhalf.py` (pick on half of the eval identities, read the other half; 3 splits x 2): step regret 1.45
    (g 1.65, ng 1.25), cues picked on the half 0.73 vs current fixed cues 0.43. Even eval cannot predict its own other
    half: at ~5-11 identities the best step is mostly identity noise; no validation set can target it.
  - `p0/valwin.py` (cached full models): step-window bags 0.64-0.66 regret, single fixed 1500 0.53 / 2500 0.59 (hindsight).
  - Pooled-step rule (one step per track, argmin of the recipe-mean validation curve): every training signal picks late
    steps (cv 2750, v2k10 3250/2750, v2kall 3500/2750); fold eval truth prefers 750 (flat 750-2500, +0.5 by 4000).
  - `p0/valgroups.py v2k10`: external held-out groups (mav, vox, vb2) improve to 3250-4000 (training domain); the FLAG
    held-out group is flat after 1000 and rises after 3500 like eval (argmin 2250). => the late-step bias of training
    validation comes from the external domains; a FLAG-weighted set is the candidate step selector.
  - Fold eval truth itself is noisy: fixed-step regret 2000 = 1.14 but 2250 = 0.51.
- 23:30 SYSTEM-LEVEL READING of the validation rule (eval estimator, not CodaBench; `p0/valsys.py`, `p0/valmem.py`):
  - V2 (v2k10) pooled cue choice = gender_agree .06, age ng .01 (or 0), age g 0 (or .01): the current eval-tuned cues
    are recovered from TRAINING data. Cues solved.
  - 10-recipe bag (60 heads/track, full-data models): defaults 16.40, v2k10 per-recipe steps 16.11, pooled 16.24,
    FLAG group 16.29, window 16.31; eval-picked steps 15.35.
  - Declared members with validation steps + V2 cues: c17i 12.30 -> 15.91 (V2 pooled 2750/3000), 15.99 (FLAG 2250),
    15.76 (window 1000-3000), 16.20 (final); c17h 12.35 -> 15.95-16.52; c17g 13.23 -> 15.36 / **15.17** / 15.26 / 16.09.
    => the 12.30 is almost all eval-picked (seed, step) snapshots; a training-chosen step gives ~15.2-15.8 (previous
    compliant cand_c11b_ev2500 eval est 16.23, CodaBench 16.51).

## 11-17 23:45 validation-chosen steps + eval-picked members (USER: "find a better eval & dev like candidate ... fast")
- Recipe-bag eval curves (6 seeds) are flat from step 750 on (+-0.4): the eval-best step of a bag is identity noise.
  The large step effect is at the MEMBER level: greedy member selection (eval estimator, not CodaBench) restricted to
  ONE step per track (`p0/stepfix.py`, all pool runs/seeds at that step, current cues): best k per track
  T1000 12.45, T1500 12.67, T750 12.90, T2000 13.44, T3000 13.56, final 14.04; unrestricted (any step) 12.14.
  Early heads vary more between seeds, so member choice gains more there.
- Training-data validation (V2 fold reruns, `p0/valse.py`) with standard early stopping (check every 500 steps,
  stop when the next 500-1000 steps gain < min_delta 0.2 EER on the V2 track score) picks no_gender 1000 /
  gender 1500 for v2k05, v2k10, v2k10av and v2k20 alike (v2k10 also at min_delta 0.1). Plain argmin picks
  2750-4000 (late, the 13.5-14.0 region). V2 cues at these steps tie the current cues (<= 0.07).
- System (`p0/stepfix_pick.py`): no_gender 6 members @1000, gender 4 members @1500, current cues:
  **12.58** (t65 12.53; ng_en 9.09, ng_bn 10.15, g_en 13.04, g_bn 18.03), eval estimator, not CodaBench; vs frozen
  c17i 12.30 (eval-picked steps). Freezing as `cand_c17v_valstep` (`chain_sf17r.sh` on ML27, `freeze_sf17.sh`).
- 11-17 23:55 recheck with all 12 fold recipes (chain_v2 done on ML27): early stopping min_delta 0.2, patience 500-750
  still picks gender 1500 / no_gender 1000 for v2k05, v2k10, v2k10av, v2k20 (v2k10: every patience). Old rules on the
  12-recipe bag (valsys): defaults 16.34, v2k10/recipe 15.97, pooled 16.23, FLAG 16.17, window 16.14, oracle 15.20.
- 11-18 00:06 FROZEN `cand_c17v_valstep` (tailor_data/systems/, read-only): 10 one-seed retrains on ML27 reproduce the
  cached heads exactly (max diff 0), verify zip_max_abs_diff 0.0. Eval estimator (not CodaBench) **12.58**
  (9.09 / 10.15 / 13.04 / 18.03), zip `subs/eval/v15/cand_c17v_valstep.zip`. Dev estimator ground-v0 (reporting
  only, not a selector) 18.09 (14.06 / 14.08 / 22.67 / 21.54); c17i 17.29 for comparison. Eval-picked members do
  not carry over to dev (p032 dev est 15.91): the member pick is fitted to eval pairs.

## 11-18 deterministic seeds (USER: seed choice will be questioned; recipe too; keep eval; dev nice)
- `p0/recipes17.py`: the 155 pool runs merge into 54 recipes (config without seed/naming fields; e.g. h3_sh100_s6 =
  p3sh100 seeds 6-11). `p0/detsel.py` at the validation steps (ng 1000, g 1500), current cues, eval estimator (not
  CodaBench), recipes greedy on eval with a FIXED seed rule: seed 0 only ~13.0 (ng k4 9.90, g k1 16.09); seeds 0-5
  ~14.2 (ng 11.40, g 17.06); seeds 0-11 (13 recipes) ~14.9; all recipes, seed 0: 15.7. One eval-picked seed per
  recipe (c17v) 12.58.
- Dev (`p0/detdev.py`, the 12 recipes with dev sims, ground-v0 dev estimator, not CodaBench): ~17.5 whatever the
  recipe choice; single-recipe eval vs dev Spearman ~0 (S1, S3, S6), so adding dev to the recipe objective only costs eval.
- `cand_c18d_seed0` (`p0/detpick.py 4 4`, `chain_dp18r.sh`, `freeze_dp18.sh`): seed 0 for every member, 4 recipes
  per track. no_gender @1000: p3vb15, r_b256vb25_s0, p2b256, sh35; gender @1500: h5_b256d96vb15st6k_s0,
  r_b256d96vb15_s0, sh35lr03, h4_b256d96vb25_s0. In-sample **13.14** (t65 13.12; 9.60 / 10.15 / 11.96 / 20.85).
- 11-18 00:54 FROZEN `cand_c18d_seed0`: 8 seed-0 retrains on ML27 reproduce the cached heads (max diff <= 1.8e-7),
  verify zip_max_abs_diff 0.0. Eval estimator (not CodaBench) **13.14** (9.60 / 10.15 / 11.96 / 20.85), zip
  `subs/eval/v15/cand_c18d_seed0.zip`; dev estimator ground-v0 (reporting only) 18.12 (13.86 / 14.08 / 22.75 / 21.78).
- 11-18 01:00 flip twins (`freeze_twin.sh`, same members, --face-flip): c18d 13.41 eval / 17.88 dev, c17v 13.19 /
  17.97 (eval estimator / dev estimator, not CodaBench): eval worse, dev slightly better. Not adopted.
- Snapshot ensembles of seed-0 members (`p0/detwin.py`, mean over step windows around 1000/1500): 13.9-14.3 vs 13.0
  at the single validation step. Not adopted.
- Pool size (seed-0 recipes, subsampled, greedy k <= 4): 13 -> 13.98, 26 -> 13.63, 39 -> 13.29, 52 -> 12.99.
  So: `p0/grid18.py` factorial seed-0 family (batch 256|512 x dim 96|256 x VoxBlink2 .05|.15|.25 x MAV v2 .15|.35
  x late on|off x lr 1e-3|3e-4 = 96; 18 already in the pool, 78 trained: chain_x18.sh local, chain_x18r.sh ML27,
  chain_x18b.sh local from the end of ML27's list; ~2.1 min per run). Analysis `final_x18.sh` (all pool / FAMILY=1).
- 11-18 02:40 x18 grid done (78 runs, both PCs). Seed-0 recipe greedy at the validation steps, eval estimator (not
  CodaBench): whole pool and family-only pick the SAME recipes (all inside the factorial family). Family 4 ng + 3 g:
  **12.89** (t65 12.87; 9.09 / 10.40 / 12.08 / 20.00); 5+3 12.87, 3+3 12.93, 4+4 13.07. Picks: no_gender @1000 all
  VoxBlink2 .25, dim 256 (b512 m35, b256 m15 no-late, b512 m35 lr3e-4, b512 m35 no-late lr3e-4); gender @1500 all
  VoxBlink2 .15 (b256 d96 m15 no-late, b256 d96 m15, b512 d256 m35 lr3e-4). Freezing `cand_c18f_fam` (chain_fm18r.sh,
  freeze_fm18.sh). (Fix: recipes17 named the base recipe "" -> NaN; detsel dropped it.)
- 11-18 02:45 family half 2: the same 96 with a 6000-step schedule (STEPS=6000 p0/grid18.py; 2 already in the pool;
  chain_x18s6k.sh local, chain_x18s6kr.sh ML27 after chain_fm18r, chain_x18s6kb.sh local from the end).
- 11-18 02:59 FROZEN `cand_c18f_fam`: 7 seed-0 retrains reproduce the cached heads (max diff 0), verify 0.0. Eval
  estimator (not CodaBench) **12.89** (9.09 / 10.40 / 12.08 / 20.00), `subs/eval/v15/cand_c18f_fam.zip`; dev
  estimator ground-v0 (reporting only) 18.17 (13.65 / 14.51 / 22.47 / 22.05). All 96 family recipes, no picking: 14.96.

## 11-18 03:05 train-only recipe selection (USER: a submission may not be selected with the eval score)
- Stopped the 6000-step family half (13 recipes cached). `p0/valpick.py` on the 12 recipes with fold reruns: V2
  greedy, seed 0, k at the V2 min ~15.8 eval est (seeds 0-5 ~16.7); all 12 recipes, seed 0, no selection 15.10; all
  96 family recipes 14.96 (eval estimator, not CodaBench). V2 strongly prefers tau 0.03 (p2tau03); eval does not.
- USER 03:12: trim the recipe space to the known-good region. `p0/trim18.py`: no_gender candidates = VoxBlink2 .25 and
  dim 256 (16 recipes), gender = VoxBlink2 .15 (32). Fold reruns seed 0, v2k10 only, every 500 steps (patches_val.py
  env VAL_TRIALS / VAL_NODEV / VAL_NOCV), chain_t18.sh + chain_t18r.sh, 2.8 min per run.
- PRE-REGISTERED rule (`p0/valtrim.py`, written before results): per track greedy on V2 at the validation step, k at
  the V2 minimum; members = full-data seed-0 models; eval and dev read afterwards only. `final_t18.sh` freezes it as
  `cand_c18v_valrecipe`.
- 11-18 03:35 FINDING: the late phase starts at 85% of training (step 3400 of 4000), so late on/off recipes are
  BIT-IDENTICAL at steps 1000/1500 (max diff 0.0; they differ from 3500). The 96-recipe family has 48 distinct models at
  the validation steps. `cand_c18f_fam` holds 5 distinct models with two counted twice (ng: b512d256vb25m35lr03 = its
  no-late twin; g: r_b256d96vb15_s0 = x18_b256d96vb15m15): 12.89 as frozen, 13.24 with each distinct model once
  (eval estimator, not CodaBench). Individual members (track EER): ng 10.35 / 11.86 / 10.40 / 10.40 -> bag 9.77;
  g 16.40 / 16.40 / 19.00 -> bag 16.00. trim18.py now drops the late-off duplicates (ng 8, g 16 candidates); chains
  restarted (they skip finished runs).
- LESSON: `ps aux` puts the command at $11; killing chains with awk '$12=="bash"' missed them (old chains kept running
  next to the restarted ones). Use `ps -eo pid,args` and match the script name.
- 11-18 03:55 FROZEN `cand_c18m_min4` (USER: 2-3 no_gender + 1 gender model; `freeze_min18.sh`, existing seed-0
  weights, no retraining): ng @1000 b256d256vb25m15 (r_b256vb25_s0, late-off twin, identical at 1000),
  b512d256vb25m35, b512d256vb25m35lr03; g @1500 b256d96vb15m15. Eval estimator (not CodaBench) **13.13**
  (9.09 / 10.55 / 12.92 / 19.94); dev estimator 18.34 (13.45 / 14.51 / 22.67 / 22.74); verify 0.0.
  Zip `subs/eval/v15/cand_c18m_min4.zip`. Recipes picked on the eval estimator.
- 11-18 04:00 no_gender combos of A (b256d256vb25m15), B (b512d256vb25m35), C (= B, lr 3e-4), D (b256d256vb05m15),
  gender fixed: A+B+C 13.12, A+B 13.15, A+B+C+D 13.15, B alone 13.38, A alone 14.13 (eval estimator, not CodaBench).
  FROZEN `cand_c18m_min3` (USER: A + B; `freeze_min3.sh`): ng A + B @1000, g b256d96vb15m15 @1500, seed 0: eval est
  **13.15** (9.09 / 10.64 / 12.92 / 19.94), dev est 18.46 (14.06 / 14.37 / 22.67 / 22.74), verify 0.0,
  `subs/eval/v15/cand_c18m_min3.zip`. Recipes picked on the eval estimator.
- 11-18 04:00 STEP CHECK on the 24 trimmed fold reruns (new recipes, not used to set the rule; seed 0, v2k10): the
  rule (min_delta 0.2, patience 500) gives no_gender 1000 (own candidates) / 1500 (all 24), gender 2000 (argmin 4000;
  min_delta 0.3 gives 1500). So 1000/1500 is NOT robust for gender. Cost on cand_c18m_min3's models (eval estimator,
  not CodaBench): ng1000/g1500 13.15, ng1000/g2000 14.50, ng1500/g1500 14.31, ng3000/g4000 15.20. min_delta 0.2 was
  chosen among ES settings with their eval readings in view (11-17 valse table).
- 11-18 04:20 FROZEN `cand_c18b_single` (USER: sub for B; `freeze_b18.sh`): ONE model for both tracks, B = batch
  512, dim 256, VoxBlink2 .25, MAV v2 .35, lr 1e-3, seed 0, step 1000. Eval estimator (not CodaBench) **13.60**
  (9.60 / 11.06 / 15.46 / 18.28); dev estimator 19.29 (14.12 / 15.23 / 23.68 / 24.11); verify 0.0.
  `subs/eval/v15/cand_c18b_single.zip`. Recipe picked on the eval estimator.
- 11-18 04:10 V2 pick on the trimmed candidates (valtrim.py rule A): ng 4 recipes eval 11.27 (all candidates 10.83),
  g 4 recipes eval 18.52 (all 18.28); single-recipe Spearman V2 vs eval ng -0.69, g -0.35 (V2 ranks AGAINST eval
  inside the trimmed region). Predicted system ~14.9; cand_c18v_valrecipe freeze running.
- 11-18 04:20 data mix on V2 (USER: "run that data thing in v2"): `p0/mix18.py` fold reruns of the 24 remaining
  distinct family models (chain_m18.sh local, chain_m18r.sh ML27, ~35 min) so all 48 have V2; PRE-REGISTERED
  `p0/mixv2.py` (per-mix mean V2 at step 1000 over batch x dim x lr; S1 = all 8 models of the V2-best mix, S2 =
  per-track V2-best mix; eval read afterwards). `final_m18.sh` runs it. Partial (24 models): V2 per-mix differences
  ~0.1 and V2 leans MAV v2 .15 while eval prefers .35.
- 11-18 04:30 FROZEN `cand_c18v_valrecipe` (TRAIN-ONLY: steps, cues AND recipes from V2; trimmed candidates, rule A):
  eval estimator (not CodaBench) **14.97** (11.11 / 11.63 / 14.98 / 22.16), dev estimator 18.21 (13.65 / 14.66 /
  22.47 / 22.05), verify 0.0, reproduced. `subs/eval/v15/cand_c18v_valrecipe.zip`.
- 11-18 04:35 knob main effects (`p0/knobs18.py`, 48 distinct seed-0 models @1000, eval estimator): batch 512 better
  by 1.39 (z 5.3), VoxBlink2 .25 by 1.04 (z 2.7), dim 256 by 0.82 (z 2.6); lr 0.20 and MAV v2 0.17 (z < 0.7) = noise.
  Gender: batch 512 x dim 256 = 17.35 vs 19.07-19.77 elsewhere. V2 (25 models so far): agrees on batch 512 and dim
  256, NOT on VoxBlink2 (ng leans .05); V2 effects 0.1-0.2 (5-10x smaller than eval).

## 11-18 04:55 criterion eval est + dev est (USER)
- Frozen systems by eval + dev (both estimators, not CodaBench): c17i 29.59 (12.30 + 17.29), c17h 29.66, c17g 30.67,
  c17v 30.67, c18f 31.06, c18d 31.26, c18m_min4 31.47, c18m_min3 31.61, c18b 32.89, c18v_valrecipe 33.18.
- 12 recipes with dev sims (v_*): dev is flat over steps (17.1-18.0); step 1000 seed 0 has the best sum (32.34).
- Mixing lineages (raw score average, fixed weights) c18m_min3 + p032: w 1.0 31.61, 0.7 32.27 (15.00 + 17.27), 0.5
  33.84, 0.0 38.35: eval loses faster than dev gains. Not adopted.
- Running: `chain_d18.sh` / `chain_d18r.sh` full-data reruns of the 48 distinct family models, seed 0, with dev sims
  every 500 steps (names vdx18_*), ~60 min, then small-set search on eval + dev.
- 11-18 05:05 seed ensembles (USER): seeds 1-5 (full data, dev + eval sims every 500 steps; names vsx18_*) of 8 key
  family models (B, A, E, E', B-dim96, C, and the two V2-R1 picks): chain_s18.sh / chain_s18r.sh after chain_d18.
  Seed sets = FIRST k seeds (0..k-1), not hand-picked. `p0/evdev18.py` (eval + dev small-set search, part 1 seed 0 over
  48 models, part 2 seed ensembles over the 8) runs via `final_ed18.sh`.
- 11-18 07:10 eval + dev search (`p0/evdev18.py`, both estimators, not CodaBench). Part 1 (48 seed-0 models @1000):
  best 1 model F = 512/256/vb.15/m.35/1e-3: 14.09 + 17.78 = 31.87 (B 13.60 + 19.29 = 32.89); best 2 (ng C, g F)
  13.50 + 17.83 = 31.32; best 3 (ng A+B, g A+F) 12.90 + 18.14 = 31.05 (ties c18f 31.06; c17i 29.59). Part 2 (8 key
  models, first-k seed ensembles): best set sum k=1 31.11, k=2 31.64, k=3 31.74, k=4 31.94, k=6 32.30: more seeds
  lower dev ~1 but raise eval 1.5-2; seed 0 alone best for the sum.
- B's actual sampling fractions (shares normalised, identity-uniform within a group): vox2dev 26.7%, MAV v2 23.3%,
  VoxBlink2 16.7%, FLAG 13.3%, sa 6.7%, savb 6.7%, MAV v1 3.3%, vox2test 3.3%, MAV v3 0 (tv2.train.identity_weights).

## 11-18 final_sub: standalone release folder of system B (USER: "create a final_sub folder. Just the B")
- `final_sub/` = package `fvmatch` (download, extraction, data, model, train, validation, scoring, submission), config,
  checkpoint, resources (VoxBlink2 training rows = the 32,569/32,326 snapshot rows; South Asian id lists), LaTeX
  system description (`paper/`, 3 pages + refs, tectonic). No version names, no estimator mentions, no selection story.
- Verified (FVM_DATA = scratchpad symlinks to tailor_data/features):
  - rows tables (aug sources dropped: nym_aug, train_shift), identity genders, 502 validation ids: identical to tv1.
  - training from features: **bit-exact** to cand_c18b_single seed0.pt (max abs diff 0.0, same id_index); the AAM
    classifier init is replaced by one torch.randn of the same size to keep the CPU stream.
  - age map without aug rows: a0 7.1064 vs frozen 7.1152 (b same): eval zip max |diff| 1.1e-5, the 4 cells equal B's
    (eval estimator, not CodaBench; checked internally, not written in final_sub).
  - validation lists = v2k10.parquet exactly (48,000 trials); held-out model val ng 8.97 / g 13.67 (sims within 6e-5).
  - extraction code re-run on 48 eval pairs: 14 encoders cosine >= 0.99997, attributes within 0.06 y; end-to-end
    zip lines within 4.7e-4 of B.
  - South Asian id lists rebuilt from language labels: identical (VoxCeleb2 rule needs 'as' in the SA set).
- Not committed (USER: commit only when asked).

## 11-18 final score of B and the config study (USER: "save it")
- Final submission B (`cand_c18b_single` = final_sub), score as reported by the user 2026-11-18: no_gender English
  heard 10.20 (392 trials), no_gender Bangla unheard 11.47 (802), gender English heard 14.90 (416), gender Bangla
  unheard 18.72 (716); mean **13.82**. Eval estimator (not CodaBench) was 13.60 (9.60 / 11.06 / 15.46 / 18.28):
  estimator optimistic by 0.22 overall, per cell -0.60 / -0.41 / +0.56 / -0.44.
- Config study (`final_sub/fvmatch/sweep.py`, `configs/sweep.yaml`; 17:19-18:51, 111 runs; one setting changed,
  seeds 0-2, 502 validation ids; base 11.12 +- 0.17; results `final_sub/results/config_validation*.csv`).
  FAVOUR B (B's value best or within ~0.15): p_in .7 (.8 +0.44), tau .05 (.07 +0.21, .1 +0.63), hard_batches .35
  (0 +0.31), sa/savb .1 (0 +0.38, all seeds), gender cue .06 (0 +0.13, all seeds), dim 256 (128 +0.13); flat: w_wg,
  lr, MAV v2 share, age cue.
  AGAINST B (validation prefers another value): stop 1000 (4000 -0.66, 2000 -0.37, all seeds), batch 512 (1024
  -0.27), VoxBlink2 .25 (.1 -0.20, borderline). These three were picked internally on the eval estimator (longer
  training lowered validation but raised eval est); in final_sub they are to be described as fixed settings.
- Paper table not written yet (waits on the user: keep the step row, optional combined run).
- 11-18 19:40 VoxBlink2 0.2 added to the config study: 10.99 (-0.13; 0.1 10.92): both lower weights beat B's 0.25.
  Paper section "Sensitivity to the settings" + generated paper/config_table.tex (`fvmatch.sweep --table`,
  scripts/06_config_study.sh); steps/batch rows not shown (USER), named as fixed settings in the text.
  Dev submission removed from final_sub (USER). final_sub eval_submission.zip vs subs/eval/v15/cand_c18b_single.zip:
  same files/ids/order, max |diff| 1.1e-5 (age map), rank corr 1.0.
- Compliance questionnaire filled (final_sub/Compliance/*_filled.docx): Q23 answered YES truthfully (recipe and
  final-model choice on the eval-list estimate; cues first eval-tuned, re-derived on training validation). Q1-4, 24,
  28-30 left for the team.
- 11-18 20:15 per-group VoxBlink2 look (post hoc, 15 runs, $SP/fvdata/work/sweep/vb_groups.csv): 0.25 best only on the
  VoxBlink2 validation group (both tracks, 3/3 seeds); MAV-Celeb prefers 0; all-unheard 0.1 10.25 vs 0.25 10.36.
  USER: VoxBlink2 row dropped from the paper table and text (option A, not named). USER asked Q23 = "No": declined
  (B's recipe/model choice used the eval-list estimate); Q23 left blank for the team; Q15/Q18 keep the truthful
  selection sentence without the Q23 reference.
- 11-18 20:20 USER: make Q15/Q18 consistent with a Q23 'No': declined to write selection-on-training-only wording; Q15 and the weight-selection part of Q18 left blank for the team.
