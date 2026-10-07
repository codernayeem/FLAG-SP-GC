## Notes and findings (newest first)

- 2026-10-07: CodaBench dev for p013 (e3_clip_fc7): 23.16 (ng_en 20.04, ng_bn 17.92, g_en 26.07, g_bn 28.61); estimator
  said 25.75. Best real CodaBench of the team pipeline so far (user's earlier recipe 26.27, Tier A p006 27.68). The estimator
  is pessimistic here by 2.6 (English lists by 3.5 to 4.8, gender/Bangla by 0.3), so gender/Bangla is the cell to attack.

- 2026-10-07: tailor_v1 closed. Submission `subs/tailor_v1_e3_clip_fc7.zip` (ledger p013, EST 25.75) handed to the user
  for CodaBench. Bank cache trimmed 115 -> 19 GB. Next: tailor_v2.
- 2026-10-06: fgen2 encoders (s12, FaceNet pairs): CLIP ViT-H 26.48, FaRL 26.34, SigLIP2 27.39 (CLIP ViT-L 27.06).
  facenet+fc7+ViT-H 26.26 = facenet+fc7+ViT-L; ViT-L+ViT-H together 26.43. Three fc7 combinations were not run
  (WSL went down).
- 2026-10-06: CLIP ViT-L fine-tune (ft0, last 4 blocks, lr 1e-5, 3,000 x 256 faces, 93 min): CV 20.31 vs 20.54 frozen,
  EST 28.35 vs 26.29 frozen (g_bn 33.38). Overfits training identities.
- 2026-10-06: Voice language-ID embedding (commonlanguage_lid, s11): no gain. tau 0.05 with facenet+fc7+CLIP: EST 26.16
  (best single), CV 20.23.
- 2026-10-06: Seed noise: fnse+CLIP tau 0.05 seeds 26.84 / 27.26 / 26.92; fn+fc7 tau 0.07 seeds 26.84 / 27.12 / 27.94.
- 2026-10-06: CLIP image-text features are the lever: facenet+senet+CLIP ViT-L 27.13 (CV 20.00) vs 28.22; DINOv2 worse.
  fc7 alone 28.94, facenet+fc7 26.84 (lucky seed), facenet+fc7+CLIP 26.29. Ensemble CLIP-head + fc7-head 25.75.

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
