# E1 language-blind age cues on fam6_d1_full_ageall (2026-10-25 19:07)

CV: holdout family fam6_d1. est_*: all-identity family fam6_d1_full_ageall, ground-truth estimator (NOT CodaBench).
Every variant is applied the same way to every list. Settings in brackets (CV) were chosen on local CV only.
Rule: estimator at least 0.35 better than row 1 and CV not worse by more than 0.10.

| variant                         |   cv_overall |   est_ng_en |   est_ng_bn |   est_g_en |   est_g_bn |   est_overall | zip          |
|:--------------------------------|-------------:|------------:|------------:|-----------:|-----------:|--------------:|:-------------|
| p024 (aud6, w 0.06)             |        15.64 |       19.44 |       17.92 |      23.22 |      23.43 |         21    | p024_v00.zip |
| no age cue                      |        16.39 |       20.24 |       16.5  |      25.46 |      22.34 |         21.13 | p024_v01.zip |
| aud6, w 0.06 cap None (CV)      |        15.64 |       19.44 |       17.92 |      23.22 |      23.43 |         21    | p024_v02.zip |
| aud24, w 0.06                   |        15.44 |       19.25 |       18.07 |      24.03 |      23.71 |         21.27 | p024_v03.zip |
| aud24, w 0.06 cap None (CV)     |        15.44 |       19.25 |       18.07 |      24.03 |      23.71 |         21.27 | p024_v04.zip |
| ridge, w 0.06                   |        15.52 |       19.25 |       16.93 |      24.85 |      22.48 |         20.88 | p024_v05.zip |
| ridge, w 0.06 cap 16.0 (CV)     |        15.41 |       19.44 |       16.79 |      24.64 |      22.48 |         20.84 | p024_v06.zip |
| ens, w 0.06                     |        15.3  |       19.64 |       17.64 |      23.83 |      22.75 |         20.96 | p024_v07.zip |
| ens, w 0.06 cap None (CV)       |        15.3  |       19.64 |       17.64 |      23.83 |      22.75 |         20.96 | p024_v08.zip |
| aud6, w 0.06, dur d0 1.0 (CV)   |        15.57 |       19.44 |       17.64 |      23.22 |      23.3  |         20.9  | p024_v09.zip |
| aud6, w 0.06, fgate t 40.0 (CV) |        15.62 |       19.64 |       17.78 |      23.83 |      22.75 |         21    | p024_v10.zip |

Verdict: no variant passes the rule: keep p024's cue

Per CV cell:

| variant                         |   flag_heard/gender |   flag_heard/no_gender |   mav_heard/gender |   mav_heard/no_gender |   mav_unheard/gender |   mav_unheard/no_gender |   vox_unheard/gender |   vox_unheard/no_gender |   cv_overall |
|:--------------------------------|--------------------:|-----------------------:|-------------------:|----------------------:|---------------------:|------------------------:|---------------------:|------------------------:|-------------:|
| p024 (aud6, w 0.06)             |               17.89 |                  11.61 |              16.45 |                 12.65 |                19.15 |                   13.9  |                12.8  |                    9.25 |        15.64 |
| no age cue                      |               19.79 |                  12.44 |              16.65 |                 12.1  |                19.75 |                   13.6  |                12.6  |                    8.9  |        16.39 |
| aud6, w 0.06 cap None (CV)      |               17.89 |                  11.61 |              16.45 |                 12.65 |                19.15 |                   13.9  |                12.8  |                    9.25 |        15.64 |
| aud24, w 0.06                   |               18.13 |                  11.37 |              16.7  |                 12.45 |                18.95 |                   13.3  |                13    |                    9.3  |        15.44 |
| aud24, w 0.06 cap None (CV)     |               18.13 |                  11.37 |              16.7  |                 12.45 |                18.95 |                   13.3  |                13    |                    9.3  |        15.44 |
| ridge, w 0.06                   |               18.36 |                  12.2  |              16.1  |                 11.75 |                18.6  |                   12.9  |                12.75 |                    8.85 |        15.52 |
| ridge, w 0.06 cap 16.0 (CV)     |               18.01 |                  11.85 |              16.15 |                 11.9  |                18.8  |                   13    |                12.55 |                    8.85 |        15.41 |
| ens, w 0.06                     |               17.77 |                  11.49 |              16.45 |                 12.25 |                18.7  |                   13.25 |                12.85 |                    9    |        15.3  |
| ens, w 0.06 cap None (CV)       |               17.77 |                  11.49 |              16.45 |                 12.25 |                18.7  |                   13.25 |                12.85 |                    9    |        15.3  |
| aud6, w 0.06, dur d0 1.0 (CV)   |               17.89 |                  11.49 |              16.5  |                 12.6  |                19.05 |                   13.85 |                12.75 |                    9.25 |        15.57 |
| aud6, w 0.06, fgate t 40.0 (CV) |               18.25 |                  11.49 |              16.55 |                 12.55 |                18.95 |                   13.8  |                12.65 |                    9.3  |        15.62 |
