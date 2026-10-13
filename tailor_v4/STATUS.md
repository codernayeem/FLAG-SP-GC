# tailor_v4 automatic run (tailor_v4/auto.py)

Snapshot s2: VoxBlink2 voice 32,326 / face 32,569 rows; 6,190 South Asian VoxBlink2 speakers (Hindi 4,487, other 1,703). p019: holdout CV 16.69, EST 21.39 (CodaBench 17.90).

- 2026-10-10 18:02 stage 1: probe sweep (seeds 0-2)
- 2026-10-10 18:41 probe ref_s1: CV 17.20 EST 22.03 (sum 39.23)
- 2026-10-10 18:41 probe s2_5050: CV 16.93 EST 21.74 (sum 38.67)
- 2026-10-10 18:41 probe s2_4060: CV 17.20 EST 21.66 (sum 38.86)
- 2026-10-10 18:41 probe s2_3070: CV 17.27 EST 21.86 (sum 39.13)
- 2026-10-10 18:41 probe s2_lang: CV 17.29 EST 21.92 (sum 39.21)
- 2026-10-10 18:41 probe s2_lang4060: CV 17.41 EST 21.54 (sum 38.95)
- 2026-10-10 18:41 probe s2_sa30: CV 17.31 EST 21.58 (sum 38.89)
- 2026-10-10 18:41 probe s2_rows: CV 17.51 EST 21.96 (sum 39.47)
- 2026-10-10 18:41 stage 2: confirm with seeds 10-14: ['s2_5050', 's2_4060', 's2_sa30'] + ref_s1
- 2026-10-10 19:09 confirm s2_5050: CV 17.16 EST 21.67 (sum 38.83)
- 2026-10-10 19:09 confirm s2_4060: CV 17.16 EST 21.71 (sum 38.87)
- 2026-10-10 19:09 confirm s2_sa30: CV 17.32 EST 21.74 (sum 39.06)
- 2026-10-10 19:09 confirm ref_s1: CV 17.38 EST 21.92 (sum 39.30)
- 2026-10-10 19:09 stage 3: winner s2_5050; full fam6 family (holdout twin, then all identities)
- 2026-10-10 19:32 family fam6_v4_5050: CV 16.55 EST 21.87; fam6_v4_5050_full: EST 21.29 (p019 CV 16.69, EST 21.39)
- 2026-10-10 19:33 RESULT: beats p019 on both. Zip subs/tailor_v4_fam6_v4_5050_full.zip; frozen p020_fam6_v4_5050_full (verify output in auto.out). TODO with the user: E: password zip, ledger p020, SYSTEMS.md, CodaBench upload.
- 2026-10-10 19:33 DONE
- 2026-10-11 (after the run): ledger p020 and SYSTEMS.md written; CodaBench 17.83 (tie with p019). E: password zip made 2026-10-12 on USER REQUEST ("keep it"). Continued in tailor_v5/.
