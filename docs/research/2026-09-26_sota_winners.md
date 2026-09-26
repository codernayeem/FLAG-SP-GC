# What made previous winners win (research, 2026-09-26)

Primary sources were read in full by four research passes: FAME 2024 system PDFs (mavceleb_baseline/description_files) and arXiv 2407.19875 and 2404.09342; FAME 2026 arXiv 2512.04814 (winner), 2512.20376 (summary), 2512.02759, 2512.06757 and 2512.02860; plus a 2023-26 survey (2407.17902 MFV-KSD, 2601.02753, 2601.13651, 2607.22923).

## Winners

| Edition / rank | Score | What won it | External identities | Test-list structure used? |
|---|---:|---|---|---|
| FAME 2024 #1 HLT (MFV-KSD) | 19.91 | ECAPA (VoxCeleb2) + ResNet-18 face (Glint360K); VoxCeleb audio-visual pre-alignment, then FAME fine-tuning; "keynote speaker" front-end (keep the dominant speaker); low LR, few epochs | yes: VoxCeleb1/2, language-filtered with VoxLingua107 | no |
| FAME 2024 #2 Audio_Visual | 20.51 | contrastive twin transformers + **"chaining cluster": K-means over test items, cross-modal cluster-prototype matching** | not stated | **YES (our Tier B, excluded)** |
| FAME 2024 #3 Xaiofei | 21.76 | FOP + dual branch + **age/gender score polarisation** (largest single gain, ~6.5 EER on their split) | age/gender models only | no |
| FAME 2026 #1 Simic | 23.99 | frozen VGGFace fc7 (4096) + SpeechBrain ECAPA penultimate (6144) + face/voice **age-gender embeddings**; linear map to 192 with **input dropout 0.9**; shared **AAM** classifier; **VoxCeleb2 pretraining (5,994 ids)**, language-matched checkpoint per condition; cosine scoring | VoxCeleb2 (language-excluded variants) | no |
| FAME 2026 #2 UZH-CL | 24.73 | ImageBind + LoRA r=4, symmetric contrastive + hard negatives; **6,059 VoxBlink identities: dev 37 -> 28**; equal-weight z-score fusion | VoxBlink (Arabic) | no |
| FAME 2026 #3/#5 RFOP, XM-ALIGN | 33.1 / 33.5 | challenge data only (shared CE + MSE alignment) | none | no |

FAME 2024 scores (~20) are not comparable to ours. They had 6 test identities per split and Urdu-trained heard lists that scored about 15. FLAG 2027 dev has 30 identities per list.

## Lessons
1. **Identity count decides everything.** Every top system used thousands of external identities. Systems that used challenge data only plateau around 33 (FAME 2026), which is our regime.
2. **Frozen classic encoders are enough**: VGGFace fc7 + ECAPA 6144-d, linear maps, dropout 0.9, a shared classifier (AAM once identities are many, CE when few).
3. **Age and gender cues** (embeddings or score polarisation) are the other consistent ingredient.
4. **Keep language filtering** (drop the unheard language from external data; VoxLingua107 LID).
5. No top system except FAME 2024 #2 used test-list structure. Our rules keep it excluded (Tier B).

## Our plan (ethical, ordered)
1. VoxCeleb2 dev (~6k ids, Bengali dropped) + test (118 ids) features: jobs `flag27-vox2dev`, `flag27-vox2test`.
2. Train heads on v4 + VoxCeleb2 (joint, plus pretrain then fine-tune): AAM shared classifier, dropout 0.9, VGGFace fc7 + WeSpeaker r293 and ECAPA 6144 pool, age/gender side blocks; the protocol v2 real-unheard columns come from held-out non-English external identities.
3. Keep Tier A scoring (+~2.5 on dev), per-track gender systems, team fusion.
4. Add voice age and gender side features and age-consistency scoring.
5. MAV-Celeb v1/v3 once the browser download is done.
