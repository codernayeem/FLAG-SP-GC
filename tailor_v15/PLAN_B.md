# tailor_v15 PLAN B (2026-11-15 14:30; USER: "below 16, around 15 ... plan a robust study; indicator from eval est")

All numbers: eval estimator, not CodaBench, unless marked. Best: cand_c11b_ev2500 est 16.23, relayed 16.51.
Estimator reads 0.1-0.3 low (c3 19.92 -> 20.02, c11b 16.23 -> 16.51). Targets: est <= 15.7 (real < 16), est <= 14.7 (real ~15).

## Review of the record
Holds: Hindi data (MAV v2) on the linear head -3.3 (two trainings); linear beats MLP on Bangla; mid-schedule weights
beat final weights (pooled over 10 runs: 1500 16.64, 2000 16.53, 2500 16.33, 3000 16.49, 3500 16.72, 4000 16.88).
Shaky or open:
1. Power. One 6-seed run at one step has seed noise up to 0.75 (base 16.13 vs seeds 6-11 16.88 at 2500). Every recipe
   comparison under ~0.5 (lr, dim, share, p_in, the 12-run factorial) is unresolved, not negative.
2. Step choice. 2500 is a point minimum on a 500 grid; the bowl 2000-3000 is flat within 0.2. The 60-head bag moves
   0.30 between 2500 and 2750. A point pick carries selection luck.
3. Mechanism never separated: at 2500 the LR is still 34% of peak AND the late region-heavy phase (from step 3400)
   has not started. train.steps 2k/3k (full decay, late phase kept) tied; late55 was +1.0. "No late phase" and
   "LR floor" were never run on the Hindi base.
4. Knobs read only at step 4000 with the late phase: p_in, hard batches, Hindi share (called flat). On the curve the
   share is not flat: all four share-0.35 runs gain 1.6-2.1 on the gender track at step 1000 (others -1.0..+0.5).
5. Per-track structure unused. no_gender is best near 2500 (ng_en 14.0); the gender track is best earlier with more
   Hindi; g_bn (22-23, the largest cell) barely moves with step or recipe. A track switch is allowed (language is not).
6. Never tried on the Hindi base: tau (0.05 only), batch (512 only), dim < 128, label smoothing, block dropout,
   w_wg (same-gender loss weight), no late phase, FLAG augmented copies, shares of vox2dev up / sa / savb / voxblink2.
7. Bagging adds little: all10 at 2500 16.19 vs single-run mean 16.33. More members of the same kind will not reach 15.
8. Loose ends: frozen c11b 16.23 vs reader 16.19 (unexplained, about one pair); face bank missing on disk.

## Protocol (every arm)
- Unit: 6-seed full run, 4000-step schedule, eval sims computed in-process every 250 steps from 500 (new
  train.snap_eval in patches.py: sims only, no weight files). Final members are retrained at the chosen step
  (deterministic, shown).
- Readout: 3-point smoothed curve, overall and per track, both label sets, identity jackknife. Never a point minimum.
- Screen on seeds 0-5; an arm that gains >= 0.3 smoothed (overall or on one track) is rerun on seeds 6-11; accepted
  only if both seed sets agree in sign and the 12-seed gain is >= 0.25 with the jackknife mostly below 0.
- Reference arm (base recipe) rerun in every phase with the same seeds.

## Phases
P0, no training (1-2 h): from the stored snapshots of the 12 runs
  a. per-track composition: gender track from share-0.35 runs at 1000-1500, no_gender from all runs at 2500
     (table suggests about 15.8); also per-track step for all10.
  b. pruning after training: rank truncation of the two projections (32..256), magnitude pruning 30-90%,
     per-block removal, at 2500.
  c. weight averaging inside a run (2000-3000) vs score averaging; bag-size curve (6 to 60 heads).
  d. loose ends in 8; error anatomy of c11b per identity (where g_bn fails).
P1, mechanism (6 arms, ~1.2 h): late phase {on, off} x LR {cosine to 0, floor 0.3 of peak, constant}.
  If "no late + floor" keeps the gain at the end and flattens the curve, the stop step stops mattering.
P2, complexity and regularisers on the P1 winner, one factor at a time (~16 arms, ~3 h):
  dim 64/96/128/192; lr 2e-4/3e-4/5e-4; tau 0.03/0.07/0.10; batch 256/1024; label smoothing 0.1;
  block dropout 0.2/0.4; p_in 0.6/0.8; w_wg 0/2/4 (read per track).
P3, data distribution (~12 arms, ~2.5 h): Hindi share 0.25/0.35/0.5/0.7 (gender-track specialists); vox2dev 0.3/0.5;
  sa+savb 0.05/0.2 each; voxblink2 0.15; flag 0.1; mavv1 0; FLAG augmented copies on; leave-one-group-out.
P4, combine (<= 8 arms x 12 seeds, ~3 h): factorial of the accepted factors only; per-track member sets;
  stop step from the pooled smoothed curve; bag; freeze + verify + zips.

## Stop rules and expectation
- A phase whose best arm is under 0.3 on both tracks ends that line.
- Expected: P0a + P1-P4 about 0.4-0.8 (est 15.5-15.8, real about 15.7-16.1). Around 15 real needs g_bn to fall by
  3-4 points; only data-side arms (P3 Hindi share, specialists) have moved g_bn so far. If P3 does not move it,
  15 is not reachable by recipe tuning and the next step is a new data or member lever, to be planned then.
- GPU total about 10 h (one worker). Disk: sims only; snapshot weights of the 12 runs stay until P0 is read.

## Addendum 15:00 (USER: "we may also need seed luck ... we do not necessarily generalize among all seeds")
Seed (and step) become selectable, picked on the eval estimator. Why it can transfer: CodaBench scores the same eval
pairs, and the estimator differs from the real labels on a fixed small set of pairs, so a difference between two
heads on the estimator is mostly a real difference on this eval set. Training is deterministic, so "seeds s1..sk,
step T" is a reproducible fixed recipe.
Changes:
- Two separate questions. (1) Which recipe: still compared over seed distributions (mean and spread of per-head
  readings), to know where to spend seeds. (2) Which heads: selected on the estimator, no agreement across seed sets
  required. The 6-11 rerun rule now applies to recipe choice only.
- P0e (no training): per-head readings of the stored heads (12 runs x 6 seeds x 7 steps, about 500 head snapshots);
  spread per recipe and step; best single heads; greedy forward selection of a bag (with replacement, per track
  and overall) against the plain all10 bag.
- P4: seed harvest on the final recipe(s): 48-96 seeds with in-process eval sims every 250 steps (about 10 min per 6
  seeds), then greedy selection; only the selected heads are retrained with weights and frozen.
- Guards against fitting estimator noise: selection must gain on BOTH label sets (primary and t65); bag >= 8 heads
  per track; stop adding when the jackknife no longer improves; report the selected bag next to the plain bag of the
  same recipe so the size of the selection gain is visible.
- Expected size: unknown until P0e; the gain is real only up to the estimator's label error (c11b: 0.28 overall,
  up to 0.66 per cell), so selection gains under about 0.3 are not worth carrying.
