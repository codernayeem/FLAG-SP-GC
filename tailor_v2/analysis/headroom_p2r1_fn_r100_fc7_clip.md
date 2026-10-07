# headroom_p2r1_fn_r100_fc7_clip

Headroom (p2r1_fn_r100_fc7_clip, seed 0, raw cosine, no score cues). Per-identity means use all rows of the held-out identity, so this is an upper bound on what cleaner single-modality inputs give.

|                           |   flag_heard/gender |   flag_heard/no_gender |   mav_heard/gender |   mav_heard/no_gender |   mav_unheard/gender |   mav_unheard/no_gender |   vox_unheard/gender |   vox_unheard/no_gender |   cv_overall |
|:--------------------------|--------------------:|-----------------------:|-------------------:|----------------------:|---------------------:|------------------------:|---------------------:|------------------------:|-------------:|
| sample face, sample voice |               22.04 |                  13.98 |              23    |                 15.85 |                25.5  |                   19.3  |                12.25 |                    8.45 |        20.2  |
| mean face, sample voice   |               20.26 |                  11.97 |              21.4  |                 14.2  |                23.55 |                   18.05 |                 9.25 |                    6.45 |        18.46 |
| sample face, mean voice   |               18.6  |                  10.78 |              19.85 |                 12.55 |                23.35 |                   16.85 |                10    |                    6.95 |        17.4  |
| mean face, mean voice     |               12.68 |                   8.65 |              17.05 |                 10.25 |                17.75 |                   14.3  |                 6.85 |                    4.65 |        13.34 |
