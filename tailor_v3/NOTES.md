# tailor_v3 notes (newest first)

Every probe = 2-head family (head_a + head_b, 3 seeds each), holdout CV v3 + estimator (EST, not CodaBench).
Reference: p017 data on these heads = n1_ref_sa20; p016 data mix = n1_ref_p016mix.

## Night 1, stage 1 (2026-10-09, `sweeps/n1_share.yaml`; seeds 0-2)
| Variant | Change vs p017 data | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| n1_ref_p016mix | no sa group, p016 shares | 18.00 | 23.24 | 20.63 | 19.35 | 26.68 | 26.29 |
| **n1_ref_sa20** | (p017: sa 0.2) | 17.54 | 22.34 | 20.44 | 19.49 | 25.05 | 24.39 |
| n1_sa15 | sa 0.15 | 17.70 | 22.87 | 20.44 | 19.77 | 26.07 | 25.20 |
| n1_sa25 | sa 0.25 | 17.72 | 22.75 | 20.83 | 20.06 | 25.05 | 25.07 |
| n1_sa20_from_v2d | sa taken from vox2dev only | 17.99 | 22.70 | 20.63 | 19.77 | 25.46 | 24.93 |
| n1_sa20_flag10 | flag 0.1 | 17.51 | 23.07 | 21.03 | 19.77 | 26.27 | 25.20 |
| n1_sa20_flag30 | flag 0.3 | 17.53 | 22.71 | 20.83 | 19.63 | 25.87 | 24.52 |
| n1_sa20_rows | within: rows | 17.85 | 23.05 | 22.02 | 19.63 | 25.46 | 25.07 |
| n1_sa20_s6000 | 6,000 steps | 17.67 | 22.53 | 20.44 | 19.49 | 25.25 | 24.93 |
| n1_late75_sa40 | sa 0.06, last 25% sa 0.4 / flag 0.3 | 17.46 | 22.54 | 21.03 | 19.49 | 24.44 | 25.20 |
| n1_late50_sa40 | same from 50% | 17.51 | 22.68 | 21.43 | 19.63 | 24.85 | 24.80 |
| n1_sa20_late75_sa40 | sa 0.2, last 25% sa 0.4 / flag 0.3 | **17.36** | 22.48 | 21.03 | 19.91 | 23.63 | 25.34 |
| **n1_sa20_late90_sa50** | sa 0.2, last 10% sa 0.5 / flag 0.3 | 17.61 | **21.89** | 20.63 | 19.20 | 23.63 | 24.11 |
- The probe reproduces the family effect of the sa share (-0.46 CV, -0.90 EST vs p016 mix).
- Share size 0.2 and FLAG 0.2 are local optima; per-clip sampling, longer training, sa from vox2dev only all lose.
- Two-phase schedules (region-heavy end of training) help CV (late75) or EST (late90); single 3-seed runs, so stage
  2 re-runs them with 5 new seeds (10-14).

## Night 1, stage 2 (`sweeps/n2_late.yaml`; 5 NEW seeds 10-14; base = p017 data, sa 0.2)
| Variant | late phase | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| n2_ref_sa20 | none | 17.71 | 22.65 | 20.44 | 19.49 | 25.87 | 24.80 |
| n2_late95_sa50 | last 5%: sa 0.5 flag 0.3 | 17.72 | 22.58 | 20.44 | 19.49 | 25.87 | 24.52 |
| n2_late90_sa50 | last 10%: sa 0.5 flag 0.3 | 17.78 | 22.29 | 20.63 | 19.49 | 24.24 | 24.80 |
| n2_late90_sa40_flag40 | last 10%: sa 0.4 flag 0.4 | 17.75 | 22.28 | 20.44 | 19.63 | 24.24 | 24.80 |
| n2_late90_sa60 | last 10%: sa 0.6 flag 0.25 | 17.76 | 22.16 | 20.44 | 19.49 | 24.03 | 24.66 |
| **n2_late85_sa50** | last 15%: sa 0.5 flag 0.3 | 17.71 | **22.12** | 20.63 | 19.77 | 23.42 | 24.66 |
| n2_late75_sa40 | last 25%: sa 0.4 flag 0.3 | **17.51** | 22.36 | 21.03 | 19.77 | 23.83 | 24.80 |
- Seed noise (ref, seeds 0-2 vs 10-14): CV 17.54 vs 17.71, EST 22.34 vs 22.65.
- A region-heavy end phase lowers EST by 0.3-0.5 in both seed sets, mostly gender/English (25.9 -> 23.4-24.2), with
  CV unchanged (late 10-15%) or better (late 25%). Chosen for stage 3: last 15% (sa 0.5, flag 0.3), the middle of
  the good range rather than the single best cell.

## Night 1, stage 3: full family with the end phase (`sweeps/n3_family.sh`; last 15%: sa 0.5, flag 0.3) -> p018
| Member | holdout CV | holdout EST | (p017 recipe) | full EST | (p017 recipe) |
|---|---:|---:|---:|---:|---:|
| fn + r100 + CLIP-L | 17.71 | 22.41 | 17.58 / 22.83 | 22.32 | 22.57 |
| fn + r100 + fc7 + CLIP-L | 17.97 | 22.13 | 17.93 / 22.63 | 22.06 | 22.43 |
| MLP (fn + fc7 + CLIP-L) | 18.07 | 22.84 | 18.36 / 25.07 | 22.67 | 24.09 |
| fn + FaRL + CLIP-H | 17.92 | 23.32 | 18.07 / 23.63 | 23.08 | 23.23 |
| **family fam6_l85 / fam6_l85_full** | **16.85** | **22.06** | 16.95 / 22.70 | **21.71** | 22.24 |
- Family full: ng_en 20.24, ng_bn 19.06, g_en 23.83, g_bn 23.71 (p017: 20.24, 19.06, 24.85, 24.80). Wins on CV and
  EST, no cell worse. The MLP head gains most (-1.4 to -2.2 EST). Frozen as p018_fam6_l85_full.
