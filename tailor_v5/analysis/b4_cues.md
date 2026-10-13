# B4b cue variants on p021 (2026-10-13 00:58)

CV: holdout family fam6_add100ft (language-gated variants equal the original on CV: CV has no Bangla lists).
est_*: all-identity family fam6_add100ft_full, ground-truth estimator (NOT CodaBench).
age-gate t on CV overall: {2.0: 16.402251184832373, 5.0: 16.26800947871562, 10.0: 16.263388625591848, 20.0: 16.119905213260186}

| variant                  |   cv_overall |   est_ng_en |   est_ng_bn |   est_g_en |   est_g_bn |   est_overall |
|:-------------------------|-------------:|------------:|------------:|-----------:|-----------:|--------------:|
| p021 as submitted        |        15.98 |       19.44 |       18.21 |      24.03 |      23.16 |         21.21 |
| age cue off on Bangla    |        15.98 |       19.44 |       16.93 |      24.03 |      22.21 |         20.65 |
| gender cue off on Bangla |        15.98 |       19.44 |       18.35 |      24.03 |      23.16 |         21.25 |
| both cues off on Bangla  |        15.98 |       19.44 |       17.07 |      24.03 |      22.21 |         20.69 |
| no age cue               |        16.82 |       20.04 |       16.93 |      25.66 |      22.21 |         21.21 |
| agegate_20.0             |        16.12 |       19.44 |       18.35 |      24.24 |      23.02 |         21.26 |
| ridge age cue            |        15.8  |       19.44 |       17.78 |      24.44 |      22.21 |         20.97 |

Per CV cell:

| variant                  |   flag_heard/gender |   flag_heard/no_gender |   mav_heard/gender |   mav_heard/no_gender |   mav_unheard/gender |   mav_unheard/no_gender |   vox_unheard/gender |   vox_unheard/no_gender |   cv_overall |
|:-------------------------|--------------------:|-----------------------:|-------------------:|----------------------:|---------------------:|------------------------:|---------------------:|------------------------:|-------------:|
| p021 as submitted        |               18.84 |                  11.97 |              16.9  |                 12.4  |                19.45 |                   13.65 |                12.25 |                    8.25 |        15.98 |
| age cue off on Bangla    |               18.84 |                  11.97 |              16.9  |                 12.4  |                19.45 |                   13.65 |                12.25 |                    8.25 |        15.98 |
| gender cue off on Bangla |               18.84 |                  11.97 |              16.9  |                 12.4  |                19.45 |                   13.65 |                12.25 |                    8.25 |        15.98 |
| both cues off on Bangla  |               18.84 |                  11.97 |              16.9  |                 12.4  |                19.45 |                   13.65 |                12.25 |                    8.25 |        15.98 |
| no age cue               |               20.38 |                  12.56 |              16.7  |                 12.25 |                20.15 |                   14.2  |                11.9  |                    8.4  |        16.82 |
| agegate_20.0             |               19.19 |                  12.09 |              16.9  |                 12.4  |                19.6  |                   13.6  |                12.15 |                    8.2  |        16.12 |
| ridge age cue            |               19.19 |                  12.2  |              16.15 |                 11.55 |                18.95 |                   12.85 |                12    |                    8.1  |        15.8  |
