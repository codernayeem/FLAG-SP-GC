# E5 pitch / vocal-tract cue on fam6_d1_full_ageall (2026-10-26 00:39)

est_*: ground-truth estimator (NOT CodaBench). Same term on every list; weights chosen on local CV.

| variant                     |   cv_overall |   est_ng_en |   est_ng_bn |   est_g_en |   est_g_bn |   est_overall |
|:----------------------------|-------------:|------------:|------------:|-----------:|-----------:|--------------:|
| p024                        |        15.64 |       19.44 |       17.92 |      23.22 |      23.43 |         21    |
| f0, w 0.02 (CV)             |        15.68 |       19.25 |       18.63 |      23.83 |      23.98 |         21.42 |
| vtl, w 0.02 (CV)            |        15.61 |       19.05 |       18.63 |      24.44 |      24.11 |         21.56 |
| f0 w 0.02 + vtl w 0.02 (CV) |        15.63 |       19.05 |       18.63 |      24.44 |      23.98 |         21.52 |

Verdict: no variant passes: no pitch cue

Per CV cell:

| variant                     |   flag_heard/gender |   flag_heard/no_gender |   mav_heard/gender |   mav_heard/no_gender |   mav_unheard/gender |   mav_unheard/no_gender |   vox_unheard/gender |   vox_unheard/no_gender |   cv_overall |
|:----------------------------|--------------------:|-----------------------:|-------------------:|----------------------:|---------------------:|------------------------:|---------------------:|------------------------:|-------------:|
| p024                        |               17.89 |                  11.61 |              16.45 |                 12.65 |                19.15 |                   13.9  |                12.8  |                    9.25 |        15.64 |
| f0, w 0.02 (CV)             |               18.01 |                  11.37 |              16.9  |                 12.75 |                19.6  |                   13.75 |                12.65 |                    9.35 |        15.68 |
| vtl, w 0.02 (CV)            |               17.89 |                  11.26 |              16.8  |                 12.25 |                19.65 |                   13.65 |                13.1  |                    9.5  |        15.61 |
| f0 w 0.02 + vtl w 0.02 (CV) |               17.65 |                  11.37 |              17.05 |                 12.45 |                19.85 |                   13.65 |                12.95 |                    9.4  |        15.63 |
