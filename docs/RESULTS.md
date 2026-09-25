# Master results

Every training and evaluation run, newest last. EER in percent, lower is better.
Local CV = protocol v2 unless noted: 5 identity-disjoint folds (unseen speakers), pooled with
identity-bootstrap 95% CI. Std/Gen-En = unseen + heard; Std/Gen-Shift = unseen + degraded audio
(proxy for unheard, not a language change); Std-Seen = seen speakers, held-out segments;
`overall` = official-like mean (heard pair + unheard stand-in when available).
Dev = CodaBench numbers from the ledger (true unseen + unheard).

| time (UTC) | name | method | result | comment |
|---|---|---|---|---|
| 2026-09-25 20:58 | head_provided | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.8, cls_loss=ce, w_mse=0.5, epochs=40 | local CV: Std-En 28.07, Gen-En 36.99 | Head on the organiser features only (VGGFace fc7 + provided ECAPA): CE + MSE, XM-ALIGN style.; protocol v1; run 20260925T205826Z_6f770242 <!--key:20260925T205826Z_6f770242--> |
| 2026-09-25 21:28 | v00 | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.5, cls_loss=ce, w_mse=0.1, batch_gender_mode=mixed, epochs=40 | local CV: Std-En 30.12, Gen-En 37.28 | protocol v1; run 20260925T212800Z_aa4bafd4 <!--key:20260925T212800Z_aa4bafd4--> |
| 2026-09-25 21:37 | v01 | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.5, cls_loss=ce, w_mse=0.1, batch_gender_mode=same, epochs=40 | local CV: Std-En 33.86, Gen-En 37.60 | protocol v1; run 20260925T213756Z_674f68af <!--key:20260925T213756Z_674f68af--> |
| 2026-09-25 21:47 | v02 | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.5, cls_loss=ce, w_mse=0.5, batch_gender_mode=mixed, epochs=40 | local CV: Std-En 29.21, Gen-En 37.56 | protocol v1; run 20260925T214753Z_ead507cc <!--key:20260925T214753Z_ead507cc--> |
| 2026-09-25 21:57 | v03 | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.5, cls_loss=ce, w_mse=1.0, batch_gender_mode=same, epochs=40 | local CV: Std-En 34.50, Gen-En 36.63 | protocol v1; run 20260925T215727Z_f7a0864b <!--key:20260925T215727Z_f7a0864b--> |
| 2026-09-25 23:15 | head_arcface_ecapa | head face_encoders=['arcface_r50', 'adaface_ir101', 'face_attr'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.8, cls_loss=ce, w_mse=0.5, epochs=40 | local CV: Std-En 38.30, Gen-En 42.84 | New face encoders (ArcFace r50 + AdaFace IR-101 + genderage/age) with the provided ECAPA voices.; protocol v1; run 20260925T231525Z_3b2a169b <!--key:20260925T231525Z_3b2a169b--> |
| 2026-09-25 23:23 | head_provided | head face_encoders=['vggface_fc7'], voice_encoders=['ecapa_provided'], arch=mlp, p_in=0.8, cls_loss=ce, w_mse=0.5, epochs=40 | local CV: Std-En 30.39, Gen-En 37.63 | Head on the organiser features only (VGGFace fc7 + provided ECAPA): CE + MSE, XM-ALIGN style.; protocol v1; run 20260925T232346Z_6f770242 <!--key:20260925T232346Z_6f770242--> |
| 2026-09-25 19:20 | fop_baseline_p00 | FOP (organiser recipe: VGGFace fc7 + ECAPA, gated fusion, CE + 2*OPL, lr 1e-5, bs 128), early stop on 10 held-out train ids, retrain on 70 ids for 82 epochs | held-out 10 ids: Std 31.71, Gen 45.81; dev zips built (day-1 direction check, not yet uploaded) | P00; run 20260925T192019Z_fop_baseline; organiser dev reference 32.54/38.12/32.99/44.01 (36.92) <!--key:fop_p00--> |
| 2026-09-25 20:10 | fop_localcv | FOP, fixed 82 epochs, 5-fold identity CV | local CV: Std-En 35.61 [32.6, 38.7], Gen-En 43.30 [40.3, 46.2] | protocol v1; epoch count chosen on ids that also appear in CV test folds (slightly optimistic) <!--key:fop_localcv_v1--> |
| 2026-09-26 00:40 | unimodal_face_check | same-modality verification on train ids, 4000 trials, cosine | arcface_r50 1.95, adaface_ir101 2.05, arcface_r100 2.10, vggface_fc7 8.50; face_attr gender acc 95.66% | P03 sanity; strong face-ID encoders did not transfer to cross-modal (see head_arcface_ecapa) <!--key:unimodal_face_full--> |
| 2026-09-26 00:40 | unimodal_voice_check | same-modality verification on train ids, 4000 trials, cosine | ecapa_provided 4.85; test subset (120 clips): wespeaker_r293 6.3, r34 6.6, ecapa_sb 6.6, wavlm_sv 13.4, ecapa_sb_pool 19.9 | P04 sanity; full voice set pending (flag27-voices-r3) <!--key:unimodal_voice_provided--> |
| 2026-09-25 23:29 | note_seed_noise | same config head_provided run locally (torch 2.13 CPU) and on Kaggle (torch 2.10) | Std-En 28.07 vs 30.39, Gen-En 36.99 vs 37.63 | about 2 points of run-to-run noise: compare configs only with repeated seeds / folds <!--key:note_seed_noise--> |
