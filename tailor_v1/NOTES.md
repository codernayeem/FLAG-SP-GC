## Notes and findings (newest first)

- 2026-10-06: Age agreement at score time (`score.age_agree`): MiVOLO face age vs audeering voice age (years), voice
  age mapped to the face scale by a linear fit on per-identity means of TRAINING ids (corr 0.82 over 7,226 ids).
  On s5_lin_center: w 0.06 gives CV 23.64 -> 22.46, EST 28.66 -> 28.22 (g_en 32.99 -> 32.18). Age alone reaches 26.5 on
  flag_heard/gender (model 24.9) but about 38 on MAV/Vox.
- 2026-10-06: Ensembles of finished runs give nothing: 4 seeds 29.03 (single 28.8-29.1); 6 diverse configs, z-scored,
  28.47 vs best single 28.54. The heads are too correlated, so new information is needed, not more heads.
- 2026-10-06: Voice window augmentation (`train.win_p`, mean of 1..4 random windows instead of the clip mean): p 0.3
  gives EST 29.03, CV 23.83 (no gain over 28.66 / 23.64).
- 2026-10-05: s5 recipe ablations (user's CodaBench 26.27 recipe on our features): recipe as given 32.33; MLP towers and
  tau 0.2 hurt here; linear tower + Center + gender agreement 28.66 (best, CV 23.64). Center and agreement add < 0.5.
- 2026-10-05: s4: facenet+senet faces, w293+ecapa_sb+r34 voices, InfoNCE, p_in 0.7: 28.97; + MiVOLO/audeering
  attribute inputs 28.54. Seeds 28.8-29.1, so differences < 0.5 are noise.
- 2026-10-05: Encoder grid: loose-crop face encoders win (senet 34.2, facenet 32.4 vs arcface/adaface 41-42); voice r34,
  ecapa_sb, ecapa_org all add to r293; wavlm does not.

- 2026-10-05: External data lifts local CV 39.0 -> 31.2 but not the estimator (39.2 -> 39.1) with ArcFace r100 +
  WeSpeaker r293. Matches the Kaggle-era finding that ArcFace on loose crops is a poor cross-modal face feature. Encoder grid next.
- 2026-10-05: Organiser FAQ: Tier A forbidden (no statistics/cohorts/normalisation from test inputs). All tailor_v1 scoring
  uses fixed models + training-only statistics.
