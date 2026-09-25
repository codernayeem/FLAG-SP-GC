# Research brief (verified 26 Sep 2026)

## Challenge sources
- Evaluation plan: https://arxiv.org/abs/2609.17913
- Site + rules: https://mavceleb.github.io/dataset/competition.html
- Repo: https://github.com/SwapnilKhandoker101/FLAG_2027 ; FOP: https://github.com/msaadsaeed/FOP
- CodaBench: https://www.codabench.org/competitions/18062/

Rules as written: "A pretrained encoder for faces or voices is allowed", 2-page ICASSP description, public working code.
Ethics: no manual labelling of test data, declare extra data and pretrained models, do not link subjects to other data sources, no redistribution.
FAME 2024 had "A pretrained model on unheard language is not allowed" (https://arxiv.org/pdf/2404.09342). FLAG 2027 does not repeat it, but the baseline voice encoder was trained on the heard language only. Treat Bengali-trained encoders as forbidden until clarified.
Direction: docs say higher = match; code reportedly negates. Resolve empirically on day 1.
MAV-Celeb v1 (English-Urdu) and v3 (English-German) "remain available", disjoint identities.

## What won before
| System | Key ingredients | Result | Source |
|---|---|---|---|
| FAME 2026 #1 (Simic et al.) | Frozen VGGFace fc7 (4096) + ECAPA penultimate (6144) + face ViT age-gender + voice ECAPA age-gender (CommonVoice); linear maps to 192; shared classifier with AAM; input dropout 0.9; cosine scoring; VoxCeleb2 pretraining of the head; language-filtered VoxCeleb2 for unheard; MAV fine-tune only for unheard | 23.99 (Eng 30.6 / Ger 17.4) | https://arxiv.org/abs/2512.04814 |
| FAME 2026 #2 (UZH-CL) | ImageBind audio+vision, LoRA r=4, symmetric contrastive + hard negatives, trained on 6k Arabic VoxBlink identities; z-score fusion on dev | 24.73; dev 37 (official data) vs 28 (external) | https://arxiv.org/abs/2512.02759 |
| FAME 2026 #5 (XM-ALIGN) | Shared classifier + MSE alignment between face and voice embeddings; CE beat AAM on small MAV data; MSE beat cosine align; average last-5-epoch weights; score fusion of 3 models | 33.51 | https://arxiv.org/abs/2512.06757 , code https://github.com/PunkMale/XM-ALIGN |
| FAME 2026 #3 RFOP | Rethought FOP | 33.11 | https://arxiv.org/abs/2512.02860 |
| FAME 2024 top-3 (Xaiofei) | FOP + dual branch, dynamic pair weighting, augmentation, score polarisation | 21.76 on V1-EU | https://arxiv.org/abs/2407.19875 |
Challenge summary with top-5 table: https://arxiv.org/abs/2512.20376

## Lessons
1. Identity count dominates. Both top teams used thousands of external identities; systems trained on ~50 challenge identities clustered around 33 EER.
2. Keep encoders frozen, train small projections with very heavy input dropout. Cross-attention fusion lost (28.92 vs 23.99).
3. Loss depends on scale: CE + MSE alignment for small data (XM-ALIGN), AAM when thousands of identities (Simic). Make it a switch.
4. Age-gender side features help. They matter even more once gender is controlled (age becomes the next cue).
5. Heard vs unheard can prefer different checkpoints (Simic: pretrain-only for heard, MAV-fine-tuned for unheard).
6. Ensembles give ~1 point.

## Encoders (verify checkpoints before use)
Voice:
- WeSpeaker ResNet293-LM, VoxCeleb2-dev (5,994 spk), CC-BY-4.0: https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM (ONNX also in https://huggingface.co/openspeech/wespeaker-models)
- WeSpeaker ResNet34-LM (same source); SimAM-ResNet VoxBlink2-pretrained + Vox2 fine-tuned exists in WeSpeaker (VoxBlink2 is multilingual: check Bengali content before use, likely blocked by ALLOW_BENGALI_PRETRAINED)
- speechbrain/spkrec-ecapa-voxceleb
- microsoft/wavlm-base-plus-sv
Face:
- InsightFace buffalo_l (SCRFD det + w600k_r50 + genderage), antelopev2 (glintr100): pip insightface
- AdaFace IR-101 WebFace12M: https://github.com/mk-minchul/AdaFace (used by UZH-CL system 1)
- Provided VGGFace fc7 (4096)

## External data practicality on Kaggle
- MAV-Celeb v1/v3: organiser links on the site; small; best first step.
- VoxCeleb2 test mp4 (118 identities, 8.9 GB) and aac (2.6 GB): https://huggingface.co/datasets/ProgramComputer/voxceleb (CC-BY-4.0). Feasible in one session.
- VoxCeleb2 dev mp4 (~270 GB in 32 GB split parts): only via streaming extraction; stretch goal.
- VoxBlink/VoxBlink2: annotation-only (YouTube links); not practical on Kaggle.
