# PLAN_V: a validation set that picks steps and cues like the eval estimator (2026-11-17)

USER 11-17: "Start working on eval-like validation set (or with cv type too..). And the member does not really
matter ig. we will just say we used these member. but ig steps & cues are most important."

## Goal
The final compliant system (separate repo) must choose its **training step per track** and its **cue weights**
(gender_agree on no_gender lists, age_agree per track) from data it may use, not from the eval estimator.
Find a validation procedure whose choices land close to the eval-estimator optimum. Members are fixed (declared).

## Truth and metric
- Truth = eval estimator (not CodaBench) on recipe bags: mean of seeds 0-5 of one recipe at step t, from the cached
  eval heads (`tailor_data/work/v15/heads`). The bag removes seed luck, so the step and cue optima are recipe-level.
- Metric = **regret**: eval EER at the validation-chosen value minus eval EER at the eval-best value, per track and
  overall, averaged over recipes. Secondary: rank correlation of the step curves. Baselines: fixed defaults
  (final step, cue weights of p032) and the plain training CV used so far.

## Candidates
- V0 plain training CV (`tv1.split.build_trials` on held-out training identities; fold runs k1-k4). Known so far:
  cue optima disagree with eval (gender_agree CV .30 vs eval .06; age on gender lists CV .02 vs eval 0).
- V1 organiser **dev lists** with our ground-v0 pseudo-labels (`ground_truth_v0/new`, back-test vs CodaBench MAE
  0.29): same list construction as eval, Bangla included, identities disjoint from eval. Dev inputs are challenge
  data released for development; the labels are our clustering pseudo-labels: whether the final system may cite this
  is a rules question for the user.
- V2 **eval-like CV**: held-out training identities, trials rebuilt to the dev/eval list structure (about 10
  identities per list, unique-voice / pair ratio ~0.8, max voice reuse 5-8, gender lists with same-gender negatives,
  "unheard" from non-English held-out speech: MAV v1 Urdu, MAV v3 German, VoxBlink2 South Asian, never Bengali).
  Structure statistics come from the DEV lists (inputs only), not from eval.

## Steps
1. V1 data: rerun 12 cached recipes (seeds 0-5) with dev sims per snapshot (`patches_val.py`, `runv.py`,
   `xrunv.sh`, `chain_v1.sh` local + `chain_v1r.sh` ML27). Determinism check: rerun eval heads == cache.
2. Truth tables (`p0/valtruth.py`): eval-best step per track per recipe; eval-best cues at that step; regret of
   defaults.
3. V1 regret (`p0/valdev.py`): steps and cues chosen on dev pseudo-labels, regret on eval.
4. V2 builder + fold reruns of the same recipes (held-out ids), regret of V0 and V2.
5. Pick the procedure with the lowest regret; write the rule down for the final repo.
