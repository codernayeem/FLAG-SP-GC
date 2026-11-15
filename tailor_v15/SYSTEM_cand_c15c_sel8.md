# cand_c15c_sel8 (frozen 2026-11-16 01:02, `freeze15h.sh`) and cand_c15b_sel12 (01:01)
- Eval estimator (not CodaBench), verified frozen rescore (zip diff 0.0):
  - **cand_c15c_sel8: 14.90** (ng_en 13.64, ng_bn 11.39, g_en 14.35, g_bn 20.22); zip `subs/eval/v15/cand_c15c_sel8.zip`
  - cand_c15b_sel12: 15.22 (13.92 / 11.14 / 14.49 / 21.33); zip `subs/eval/v15/cand_c15b_sel12.zip` (pre-registered k)
  - reference cand_c15a_pt 15.92.
- Members: plain mean of one-seed heads, separate set per track (only the gender / no_gender switch; nothing depends
  on list language; no cohort statistics; trial-independent; frozen audio encoders as in all v15 systems).
  - gender lists: heads of the 4 Hindi-0.35 recipes (sh35, sh35lr03, sh35d128lr05, sh35d128lr03), weights at steps
    500-2000 of the 4000-step schedule.
  - no_gender lists: batch 256 + dim 96, final region-heavy phase off, weights at steps 3000-4000.
  - exact (recipe, seed, step) list: `p0/harvest_pick.csv` (k = 8 / 12), member names in `freeze.out`.
- How the heads were chosen (internal research on the eval estimator, allowed by the FAQ; seed luck allowed by the
  USER 2026-11-15): harvest of 72 gender seeds and 42 no_gender seeds (`chain_h.sh`), per track best step per seed,
  top k by the track's single-head eval estimator (`p0/harvest_sel.py`, rule written before reading). Out-of-sample
  pair-split check: k = 8 keeps -0.69 vs the plain bag (gender -1.28), so the gain is broad, not a few pairs.
- Reproducibility: each pick retrained alone (`chain_sel.sh`, seed=S seeds=1), retrained heads equal the harvest
  heads (max diff 2.4e-7, `p0/check_sel.py`); training rows `--snapshot voxblink2:voice=32326,face=32569`.
- System description (compliant): an ensemble of 8 + 8 linear face-voice heads trained on permitted data with fixed
  seeds and fixed stopping steps; the gender track uses heads trained with a larger Hindi (MAV-Celeb v2) share.
