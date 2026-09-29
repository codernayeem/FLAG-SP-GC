# Declarations: pretrained models, external data, third-party code

Every encoder, checkpoint, dataset and borrowed code base is recorded here when first used.
Columns: what, where from, training data (and whether it contains Bengali speech), licence, first used, status.

## Pretrained encoders

| Name | Source | Training data | Bengali speech in training data | Licence | First used | Status |
|---|---|---|---|---|---|---|
| VGGFace (VGG-16, fc7, 4096-d) | Organiser-provided features (`train_set/features`, `dev_set/*/features`). The organisers' extractor loads `models/vgg_face_weights.h5` (Keras). The exact download URL of that file is not stated in their repo: **unverified**. | VGG Face dataset (Parkhi et al., BMVC 2015), 2.6k identities | Not applicable (face model) | Weights licence **unverified** | 2026-09-26 (P00 baseline) | In use via provided features only |
| SCRFD det_10g face detector + genderage (buffalo_l) | insightface model pack `buffalo_l`, official release https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip | insightface model zoo (detector: WIDER FACE; genderage: insightface attribute data), per insightface docs, **unverified** in detail | Not applicable (face model) | insightface pretrained models: non-commercial research use (insightface README), **verify before release** | 2026-09-26 (P03) | Face detection, alignment, gender/age attribute |
| ArcFace ResNet-50 (`w600k_r50`, 512-d) | same `buffalo_l` pack | WebFace600K (insightface model zoo) | Not applicable | as above | 2026-09-26 (P03) | Face encoder `arcface_r50` |
| ArcFace ResNet-100 (`glintr100`, 512-d) | insightface pack `antelopev2`, https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip | Glint360K (insightface model zoo) | Not applicable | as above | 2026-09-26 (P03) | Face encoder `arcface_r100` |
| AdaFace IR-101 (512-d) | https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m, revision `54f602a0737bd1ee4a4e7e9fd089a485f397fefd` (author's CVLFace release; paper arXiv 2204.00964) | WebFace12M | Not applicable | Model card: "follow the license of the training dataset" (WebFace260M terms: research only), **verify before release** | 2026-09-26 (P03) | Face encoder `adaface_ir101` |
| WeSpeaker ResNet-293 LM (256-d) | https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM, revision `6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83`, file `voxceleb_resnet293_LM.onnx` | VoxCeleb2 dev, 5,994 speakers (model card) | VoxCeleb2 is multilingual; Bengali presence **unverified**. Same training corpus as the organisers' own ECAPA. | CC-BY-4.0 (model card) | 2026-09-26 (P04) | Voice encoder `wespeaker_r293` |
| WeSpeaker ResNet-34 LM (256-d) | https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM, revision `f0c48c298fd835726c27956a5d617bad7115627e` | VoxCeleb2 dev | as above | CC-BY-4.0 | 2026-09-26 (P04) | Voice encoder `wespeaker_r34` |
| SpeechBrain ECAPA-TDNN (192-d, plus 6144-d pooled layer) | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb | VoxCeleb1 + VoxCeleb2 (model card) | as above | Apache-2.0 | 2026-09-26 (P04) | Voice encoders `ecapa_sb`, `ecapa_sb_pool` |
| WavLM Base+ x-vector (512-d) | https://huggingface.co/microsoft/wavlm-base-plus-sv | Pretraining: Libri-Light, GigaSpeech, VoxPopuli English (WavLM paper); x-vector head fine-tuned on VoxCeleb1 | Pretraining is English; fine-tuning data VoxCeleb1, Bengali presence **unverified** | model card licence **verify before release** | 2026-09-26 (P04) | Voice encoder `wavlm_sv` |
| Silero VAD 6.2.3 | pip `silero-vad` (https://github.com/snakers4/silero-vad) | Multilingual speech/non-speech data; not a speaker or language model | May include Bengali speech; it only marks speech regions and produces no speaker features | MIT | 2026-09-26 (P04) | Voice activity detection only |
| ECAPA-TDNN (192-d) | https://huggingface.co/yangwang825/ecapa-tdnn-vox2 (commit `c605f57148d4e910d4241eec714d7bc948220adb`), used through the organiser-provided features | VoxCeleb2 dev per the model card ("trained on VoxCeleb2 development data"), MUSAN and RIR augmentation | VoxCeleb2 is multilingual celebrity speech; per-language content is not listed on the model card. Bengali presence **unverified**. The organisers use this encoder for their own baseline and describe it as trained on the heard language. | Apache-2.0 (model card) | 2026-09-26 (P00 baseline) | In use via provided features only |

| FaceNet InceptionResnetV1 (512-d), `vggface2` weights | facenet-pytorch 2.6.0 model code (https://github.com/timesler/facenet-pytorch, MIT); weights https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt (port of davidsandberg/facenet 20180402-114759) | VGGFace2 | Not applicable | code MIT; weights follow VGGFace2 terms: **verify before release** | 2026-09-28 (nym), 2026-09-29 (tailor) | Face encoder `facenet` |
| AdaFace IR-50 (512-d) | https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m, revision `60a65befbcf7e19284c4f3ac730f56867ed29594` (author's CVLFace release). nym used a third-party ONNX copy (datnt114/adaface-onnx); tailor uses the author's checkpoint | WebFace4M | Not applicable | as AdaFace IR-101: **verify before release** | 2026-09-29 (tailor) | Face encoder `adaface_ir50` |
| Organiser ECAPA re-extracted | same checkpoint as the organiser features (yangwang825/ecapa-tdnn-vox2 @ `c605f57148d4e910d4241eec714d7bc948220adb`), called exactly as `competition resource/FLAG_2027/feature_extraction/extract_voice_features_ecapa.py`; parity with the provided train/dev vectors: cosine min 0.998, median 0.99994 | VoxCeleb2 dev | as above | Apache-2.0 | 2026-09-29 (tailor) | Voice encoder `ecapa_org` for sources without provided features |
| WeSpeaker ResNet-293 / ResNet-34 in PyTorch | the same pinned ONNX files converted with onnx2torch 1.5.15 (identical weights), run in fp16; cosine vs the ONNX fp32 runtime >= 0.99999 | as above | as above | as above | 2026-09-29 (tailor) | Runtime change only (ONNX Runtime was 4-8x slower on variable-length inputs) |

## External datasets

| Dataset | Source | Use | Licence / terms | First used | Notes |
|---|---|---|---|---|---|
| MAV-Celeb v1 (English-Urdu), train split | Organisers' Google Drive linked from https://mavceleb.github.io/dataset/fame-2026/competition.html and https://github.com/mavceleb/mavceleb_baseline (raw: folder 1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod, file mavceleb_v1_train.zip; splits: folder 1MEHtEVh9lSa9hNZxjEfNJnE3qrpm_PKw) | Extra training identities; labelled other-language (Urdu) validation | Research use under the MAV-Celeb terms, **verify** | 2026-09-26 (user decision) | Test splits not used (labels hidden). Identities prefixed `mavv1_`. Capped at 60 pairs per identity and language. |
| MAV-Celeb v3 (English-German), train split | Same folders, file mavceleb_v3_tran.zip | as above (German) | as above | 2026-09-26 | Prefixed `mavv3_`. |
| VoxCeleb2 test (118 identities) | https://huggingface.co/datasets/ProgramComputer/voxceleb (vox2/vox2_test_mp4.zip) | Extra training identities (faces from video frames, 16 kHz audio) | CC-BY-4.0 (dataset card) | 2026-09-26 (user decision) | Clips labelled Bengali by speechbrain/lang-id-voxlingua107-ecapa are dropped; <= 12 videos x 2 clips x 3 frames per identity. Prefixed `vox2test_`. Result (job flag27-vox2test, 2026-09-26): 118 ids (79 m / 39 f by face_attr), 2,548 clips, 7,644 pairs, 0 Bengali clips dropped; LID: 2,017 English, 286 Welsh, rest spread over other languages. |
| VoxCeleb2 dev (5,994 identities, every utterance) and VoxCeleb2 test (118 identities, every utterance) | https://huggingface.co/datasets/ProgramComputer/voxceleb: `vox2/vox2_mp4_1..6.zip` (joined dev zips; `vox2_mp4_1.zip` is served as 49,998,186,905 bytes although the Hub listing says 26,992,812,032, the served sizes add up to the split dev parts) and `vox2/vox2_test_mp4.zip` (sha256 verified) | Extra identities for training heads (tailor, local RTX 4070). Face = middle video frame, voice = the audio track at 16 kHz. Utterances whose VoxLingua107 top-1 language is Bengali are dropped (face and voice) | CC-BY-4.0 (dataset card) | 2026-09-29 (tailor; user decision "full version strictly") | Raw media stay local in the gitignored `tailor_data/raw/`; only embeddings are used |
| MAV-Celeb v1 / v3 train splits, every file | as above (organiser Drive) | tailor extracts every face frame and voice segment of the train zips (v1: 278,610 faces / 18,043 voices, 64 ids; v3: 41,650 / 3,017, 50 ids); LID drops Bengali voices | as above | 2026-09-29 (tailor) | nym extracted a 120-id subset with other encoders; not mixed |

Identity overlap with MAV-Celeb v4 (the FLAG 2027 English-Bengali split) is not documented by the organisers: **unverified**. The v4 identities are English-Bengali celebrities and v1/v3 are English-Urdu/German, so overlap is unlikely but not ruled out.

## Pretrained weights added for external-data extraction and fine-tuning

| Name | Source | Use |
|---|---|---|
| VoxLingua107 ECAPA language ID | https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa | Only to DROP Bengali clips from external data (its training data includes Bengali; it never produces features for our model) |
| VGG-Face (VGG-16) Keras weights `vgg_face_weights.h5` | https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.h5 (the file name the organiser extractor expects) | Torch port (`skt/flag/features/vggface.py`); fc7 parity with the provided features is checked by `flag.jobs.vggface` |

## Third-party code

| Code | Source | Licence | Use |
|---|---|---|---|
| FOP model and orthogonal projection loss | https://github.com/SwapnilKhandoker101/FLAG_2027 (`retrieval_model.py`, `main.py`), based on https://github.com/msaadsaeed/FOP (Saeed et al., ICASSP 2022) | No licence file in either repo: **unverified**. Vendored with attribution in `src/flag/baselines/fop.py`. | Baseline reproduction |
| Official scorer logic (`roc_curve` + `brentq` EER) | FLAG_2027 `challenge/eval_submission.py` | as above | Re-implemented in `src/flag/metrics.py` |
