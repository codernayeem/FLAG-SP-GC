# Declarations: pretrained models, external data, third-party code

Every encoder, checkpoint, dataset and borrowed code base is recorded here when first used.
Columns: what, where from, training data (and whether it contains Bengali speech), licence, first used, status.

## Pretrained encoders

| Name | Source | Training data | Bengali speech in training data | Licence | First used | Status |
|---|---|---|---|---|---|---|
| VGGFace (VGG-16, fc7, 4096-d) | Organiser-provided features (`train_set/features`, `dev_set/*/features`). The organisers' extractor loads `models/vgg_face_weights.h5` (Keras). The exact download URL of that file is not stated in their repo: **unverified**. | VGG Face dataset (Parkhi et al., BMVC 2015), 2.6k identities | Not applicable (face model) | Weights licence **unverified** | 2026-09-26 (P00 baseline) | In use via provided features only |
| ECAPA-TDNN (192-d) | https://huggingface.co/yangwang825/ecapa-tdnn-vox2 (commit `c605f57148d4e910d4241eec714d7bc948220adb`), used through the organiser-provided features | VoxCeleb2 dev per the model card ("trained on VoxCeleb2 development data"), MUSAN and RIR augmentation | VoxCeleb2 is multilingual celebrity speech; per-language content is not listed on the model card. Bengali presence **unverified**. The organisers use this encoder for their own baseline and describe it as trained on the heard language. | Apache-2.0 (model card) | 2026-09-26 (P00 baseline) | In use via provided features only |

## External datasets

None yet.

## Third-party code

| Code | Source | Licence | Use |
|---|---|---|---|
| FOP model and orthogonal projection loss | https://github.com/SwapnilKhandoker101/FLAG_2027 (`retrieval_model.py`, `main.py`), based on https://github.com/msaadsaeed/FOP (Saeed et al., ICASSP 2022) | No licence file in either repo: **unverified**. Vendored with attribution in `src/flag/baselines/fop.py`. | Baseline reproduction |
| Official scorer logic (`roc_curve` + `brentq` EER) | FLAG_2027 `challenge/eval_submission.py` | as above | Re-implemented in `src/flag/metrics.py` |
