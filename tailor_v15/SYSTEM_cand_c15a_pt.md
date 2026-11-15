# cand_c15a_pt (frozen 2026-11-15 15:38, `freeze15p.sh`)
- no_gender lists: plain mean of 10 six-seed full runs (the cand_c11b_ev2500 members), weights at step 2500 of the
  4000-step schedule (`snapmember.py 2500`).
- gender lists: plain mean of the 4 runs with Hindi share 0.35 (`_sh35`, `_sh35lr03`, `_sh35d128lr05`, `_sh35d128lr03`),
  6 seeds each, weights at step 1000 (`snapmember.py 1000`).
- Scoring: the members' fixed scoring (gender_agree / age_agree as in the base config); the only switch is the track
  (gender vs no_gender), allowed; nothing depends on list language; no cohort statistics; trial-independent.
- Training rows: `--snapshot voxblink2:voice=32326,face=32569`. Retrains exactly (deterministic snapshots).
- Selection: recipe-level per-track choice and step on the eval estimator (PLAN_B P0a, `p0/pertrack.py`); no seed picking.
- Eval estimator (not CodaBench): 15.92 (14.43 / 11.81 / 15.46 / 21.97). Zip: `subs/eval/v15/cand_c15a_pt.zip`.
