"""
nym_v0: Generate the 3 Modular Colab Notebooks for Distributed Extraction.
1. extract_faces_colab.ipynb
2. extract_voice_ecapa_colab.ipynb
3. extract_voice_wavlm_colab.ipynb
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "colab"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

def code_cell(source):
    if isinstance(source, list):
        src = [s if s.endswith("\n") else s + "\n" for s in source]
    else:
        src = [s + "\n" for s in source.split("\n")]
    # remove trailing newline from last line
    if src:
        src[-1] = src[-1].rstrip("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

def md_cell(source):
    if isinstance(source, list):
        src = [s if s.endswith("\n") else s + "\n" for s in source]
    else:
        src = [s + "\n" for s in source.split("\n")]
    if src:
        src[-1] = src[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": src}

# ==============================================================================
# NOTEBOOK 1: FACES
# ==============================================================================
cells_face = [
    md_cell([
        "# 🎭 FLAG 2027: Master Face Embeddings Extractor (Colab GPU)",
        "This notebook extracts **InsightFace (ArcFace Buffalo_L - 512D)** and **InceptionResNet (VGGFace2 - 512D)** across:",
        "- Train Real Faces (6,485 images)",
        "- Train Augmented Faces (19,455 images: Flip, Blur, Bright)",
        "- Dev Set Faces (English & Bangla - Gender & No Gender)",
        "",
        "Output is packaged into `master_face_embeddings.zip` for download."
    ]),
    code_cell([
        "# 1. Install Dependencies",
        "!pip install -q gdown onnxruntime-gpu insightface facenet-pytorch pillow tqdm pandas",
        "!nvidia-smi"
    ]),
    code_cell([
        "# 2. Google Drive Links Configuration",
        "GDRIVE_DEV_SET = '10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g'",
        "GDRIVE_TRAIN_SET = '1zMhI7afifY7HiU6kHRg22e2YzNSk_Q3R'",
        "GDRIVE_AUGMENTED_FACES = '1xqoviR9QyKY8whuI8eNpFJ0f-nuN-4RA'",
        "",
        "import os, gdown, zipfile",

        "os.makedirs('data', exist_ok=True)",
        "",
        "print('Downloading train_set.zip...')",
        "gdown.download(id=GDRIVE_TRAIN_SET, output='data/train_set.zip', quiet=False)",
        "!unzip -q data/train_set.zip -d data/train_set",
        "",
        "print('Downloading dev_set.zip...')",
        "gdown.download(id=GDRIVE_DEV_SET, output='data/dev_set.zip', quiet=False)",
        "!unzip -q data/dev_set.zip -d data/dev_set",
        "",
        "if GDRIVE_AUGMENTED_FACES:",
        "    print('Downloading augmented_faces.zip...')",
        "    if 'id=' in GDRIVE_AUGMENTED_FACES or '/d/' in GDRIVE_AUGMENTED_FACES:",
        "        gdown.download(url=GDRIVE_AUGMENTED_FACES, output='data/augmented_faces.zip', quiet=False, fuzzy=True)",
        "    else:",
        "        gdown.download(id=GDRIVE_AUGMENTED_FACES, output='data/augmented_faces.zip', quiet=False)",
        "    !unzip -q data/augmented_faces.zip -d data/augmented_faces"
    ]),
    code_cell([
        "# 3. Initialize Face Specialist Models",
        "import torch, numpy as np, pandas as pd, glob",
        "from PIL import Image",
        "from tqdm import tqdm",
        "import insightface",
        "from insightface.app import FaceAnalysis",
        "from facenet_pytorch import InceptionResnetV1",
        "",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
        "print('Using compute device:', device)",
        "",
        "# Model 1: InsightFace ArcFace Buffalo_L (512-D)",
        "app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])",
        "app.prepare(ctx_id=0, det_size=(320, 320))",
        "",
        "# Model 2: InceptionResnetV1 VGGFace2 (512-D)",
        "facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)",
        "print('[+] Both Face Models Initialized Successfully!')"
    ]),
    code_cell([
        "# 4. Feature Extraction Engine",
        "import torchvision.transforms as transforms",
        "facenet_transform = transforms.Compose([",
        "    transforms.Resize((160, 160)),",
        "    transforms.ToTensor(),",
        "    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])",
        "])",
        "",
        "def extract_faces_from_dir(img_paths, prefix=''):",
        "    arc_dict, fn_dict = {}, {}",
        "    for p in tqdm(img_paths, desc=f'Extracting {prefix}'):",
        "        fid = os.path.basename(p)",
        "        try:",
        "            img_pil = Image.open(p).convert('RGB')",
        "            # Facenet",
        "            t = facenet_transform(img_pil).unsqueeze(0).to(device)",
        "            with torch.no_grad():",
        "                emb_fn = facenet(t).cpu().numpy().flatten()",
        "                emb_fn = emb_fn / (np.linalg.norm(emb_fn) + 1e-12)",
        "            fn_dict[fid] = emb_fn",
        "            ",
        "            # Insightface",
        "            img_cv = np.array(img_pil)[:, :, ::-1] # RGB -> BGR",
        "            faces = app.get(img_cv)",
        "            if faces:",
        "                emb_arc = faces[0].embedding",
        "                emb_arc = emb_arc / (np.linalg.norm(emb_arc) + 1e-12)",
        "                arc_dict[fid] = emb_arc",
        "            else:",
        "                arc_dict[fid] = np.zeros(512, dtype=np.float32)",
        "        except Exception as e:",
        "            print(f'Error {fid}: {e}')",
        "    return arc_dict, fn_dict"
    ]),
    code_cell([
        "# 5. Run Extraction Across All Sets and Save",
        "os.makedirs('embeddings/face', exist_ok=True)",
        "",
        "# A. Train Real Faces",
        "train_real = sorted(glob.glob('data/train_set/train_set/faces/**/*.jpg', recursive=True))",
        "arc_train, fn_train = extract_faces_from_dir(train_real, 'Train Real')",
        "pd.DataFrame.from_dict(arc_train, orient='index').to_parquet('embeddings/face/arcface_train_real.parquet')",
        "pd.DataFrame.from_dict(fn_train, orient='index').to_parquet('embeddings/face/facenet_train_real.parquet')",
        "",
        "# B. Dev Faces (English & Bangla)",
        "dev_faces = sorted(glob.glob('data/dev_set/**/faces/*.jpg', recursive=True))",
        "arc_dev, fn_dev = extract_faces_from_dir(dev_faces, 'Dev Faces')",
        "pd.DataFrame.from_dict(arc_dev, orient='index').to_parquet('embeddings/face/arcface_dev.parquet')",
        "pd.DataFrame.from_dict(fn_dev, orient='index').to_parquet('embeddings/face/facenet_dev.parquet')",
        "",
        "# C. Train Augmented Faces (if available)",
        "if os.path.exists('data/augmented_faces'):",
        "    aug_faces = sorted(glob.glob('data/augmented_faces/**/*.jpg', recursive=True))",
        "    arc_aug, fn_aug = extract_faces_from_dir(aug_faces, 'Train Augmented')",
        "    pd.DataFrame.from_dict(arc_aug, orient='index').to_parquet('embeddings/face/arcface_train_aug.parquet')",
        "    pd.DataFrame.from_dict(fn_aug, orient='index').to_parquet('embeddings/face/facenet_train_aug.parquet')",
        "",
        "!zip -r -q master_face_embeddings.zip embeddings/face",
        "print('[+] Complete! Download master_face_embeddings.zip from the Colab file browser.')"
    ])
]

# ==============================================================================
# NOTEBOOK 2: VOICE ECAPA-TDNN (FULL + 6S SEGMENT MEAN/STD)
# ==============================================================================
cells_ecapa = [
    md_cell([
        "# 🎙️ FLAG 2027: Voice Specialist 1 - SpeechBrain ECAPA-TDNN (Colab GPU)",
        "This notebook extracts **SpeechBrain ECAPA-TDNN (192-D)** embeddings with **Dual Mode**:",
        "1. **Full Utterance Embedding** (`full`)",
        "2. **6-Second Segmented Slicing** with Mean Pooling (`seg_mean`) and Std Pooling (`seg_std`)",
        "",
        "Tail logic: If remaining tail $\\le 8.0\\text{s}$, single segment. If $> 8.0\\text{s}$, sliding 6s window (3s stride) with final 6s tail anchor.",
        "Output is packaged into `ecapa_voice_embeddings.zip` for download."
    ]),
    code_cell([
        "# 1. Install Dependencies",
        "!pip install -q gdown speechbrain soundfile torchaudio tqdm pandas pyarrow",
        "!nvidia-smi"
    ]),
    code_cell([
        "# 2. Google Drive Links Configuration",
        "GDRIVE_DEV_SET = '10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g'",
        "GDRIVE_TRAIN_SET = '1zMhI7afifY7HiU6kHRg22e2YzNSk_Q3R'",
        "GDRIVE_AUGMENTED_VOICES = '1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H'",
        "",
        "import os, gdown, zipfile",

        "os.makedirs('data', exist_ok=True)",
        "",
        "print('Downloading train_set.zip...')",
        "gdown.download(id=GDRIVE_TRAIN_SET, output='data/train_set.zip', quiet=False)",
        "!unzip -q data/train_set.zip -d data/train_set",
        "",
        "print('Downloading dev_set.zip...')",
        "gdown.download(id=GDRIVE_DEV_SET, output='data/dev_set.zip', quiet=False)",
        "!unzip -q data/dev_set.zip -d data/dev_set",
        "",
        "if GDRIVE_AUGMENTED_VOICES:",
        "    print('Downloading augmented_voices.zip...')",
        "    if 'id=' in GDRIVE_AUGMENTED_VOICES or '/d/' in GDRIVE_AUGMENTED_VOICES:",
        "        gdown.download(url=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False, fuzzy=True)",
        "    else:",
        "        gdown.download(id=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False)",
        "    !unzip -q data/augmented_voices.zip -d data/augmented_voices"
    ]),
    code_cell([
        "# 3. Load SpeechBrain ECAPA-TDNN",
        "import torch, torchaudio, soundfile as sf, numpy as np, pandas as pd, glob",
        "from tqdm import tqdm",
        "from speechbrain.inference.speaker import SpeakerRecognition",
        "",
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "print('Compute device:', device)",
        "ecapa_model = SpeakerRecognition.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': device})",
        "print('[+] ECAPA-TDNN Model Ready!')"
    ]),
    code_cell([
        "# 4. Dual Embedding Extraction Logic (Full + 6s Slices with Dynamic Tail)",
        "TARGET_SR = 16000",
        "WIN_SEC = 6.0",
        "STRIDE_SEC = 3.0",
        "TAIL_THRESHOLD = 8.0",
        "",
        "def slice_waveform(wav_tensor, sr=16000):",
        "    total_sec = wav_tensor.shape[-1] / sr",
        "    if total_sec <= TAIL_THRESHOLD:",
        "        return [wav_tensor]",
        "    ",
        "    win_len = int(WIN_SEC * sr)",
        "    stride_len = int(STRIDE_SEC * sr)",
        "    total_len = wav_tensor.shape[-1]",
        "    ",
        "    chunks = []",
        "    start = 0",
        "    while start + win_len <= total_len:",
        "        chunks.append(wav_tensor[..., start:start+win_len])",
        "        start += stride_len",
        "        ",
        "    # Anchor tail slice to the very end of speech",
        "    if start < total_len and total_len >= win_len:",
        "        chunks.append(wav_tensor[..., total_len - win_len:total_len])",
        "    return chunks",
        "",
        "def extract_ecapa_dual(audio_paths, desc=''):",
        "    records_full, records_mean, records_std = {}, {}, {}",
        "    for p in tqdm(audio_paths, desc=desc):",
        "        fid = os.path.basename(p)",
        "        try:",
        "            wav, sr = torchaudio.load(p)",
        "            if wav.shape[0] > 1:",
        "                wav = wav.mean(dim=0, keepdim=True)",
        "            if sr != TARGET_SR:",
        "                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)",
        "            wav = wav.to(device)",
        "            ",
        "            # 1. Full Utterance",
        "            with torch.no_grad():",
        "                emb_full = ecapa_model.encode_batch(wav).squeeze().cpu().numpy()",
        "                emb_full = emb_full / (np.linalg.norm(emb_full) + 1e-12)",
        "            records_full[fid] = emb_full",
        "            ",
        "            # 2. 6s Segments",
        "            chunks = slice_waveform(wav, TARGET_SR)",
        "            chunk_embs = []",
        "            for c in chunks:",
        "                with torch.no_grad():",
        "                    e = ecapa_model.encode_batch(c).squeeze().cpu().numpy()",
        "                    e = e / (np.linalg.norm(e) + 1e-12)",
        "                    chunk_embs.append(e)",
        "            chunk_embs = np.array(chunk_embs)",
        "            ",
        "            # Mean & Std Pooling",
        "            records_mean[fid] = chunk_embs.mean(axis=0)",
        "            records_std[fid] = chunk_embs.std(axis=0) if len(chunk_embs) > 1 else np.zeros_like(chunk_embs[0])",
        "        except Exception as e:",
        "            print(f'Error {fid}: {e}')",
        "    return records_full, records_mean, records_std"
    ]),
    code_cell([
        "# 5. Run Extraction and Save Files",
        "os.makedirs('embeddings/ecapa', exist_ok=True)",
        "",
        "# A. Dev Voices",
        "dev_wavs = sorted(glob.glob('data/dev_set/**/voices/*.wav', recursive=True))",
        "f_dev, m_dev, s_dev = extract_ecapa_dual(dev_wavs, 'Dev Voices')",
        "pd.DataFrame.from_dict(f_dev, orient='index').to_parquet('embeddings/ecapa/ecapa_dev_full.parquet')",
        "pd.DataFrame.from_dict(m_dev, orient='index').to_parquet('embeddings/ecapa/ecapa_dev_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_dev, orient='index').to_parquet('embeddings/ecapa/ecapa_dev_seg_std.parquet')",
        "",
        "# B. Train Real Voices",
        "train_real = sorted(glob.glob('data/train_set/train_set/voices/**/*.wav', recursive=True))",
        "f_tr, m_tr, s_tr = extract_ecapa_dual(train_real, 'Train Real Voices')",
        "pd.DataFrame.from_dict(f_tr, orient='index').to_parquet('embeddings/ecapa/ecapa_train_full.parquet')",
        "pd.DataFrame.from_dict(m_tr, orient='index').to_parquet('embeddings/ecapa/ecapa_train_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_tr, orient='index').to_parquet('embeddings/ecapa/ecapa_train_seg_std.parquet')",
        "",
        "# C. Train Augmented Voices (if available)",
        "if os.path.exists('data/augmented_voices'):",
        "    aug_wavs = sorted(glob.glob('data/augmented_voices/**/*.wav', recursive=True))",
        "    f_aug, m_aug, s_aug = extract_ecapa_dual(aug_wavs, 'Train Augmented Voices')",
        "    pd.DataFrame.from_dict(f_aug, orient='index').to_parquet('embeddings/ecapa/ecapa_aug_full.parquet')",
        "    pd.DataFrame.from_dict(m_aug, orient='index').to_parquet('embeddings/ecapa/ecapa_aug_seg_mean.parquet')",
        "    pd.DataFrame.from_dict(s_aug, orient='index').to_parquet('embeddings/ecapa/ecapa_aug_seg_std.parquet')",
        "",
        "!zip -r -q ecapa_voice_embeddings.zip embeddings/ecapa",
        "print('[+] Complete! Download ecapa_voice_embeddings.zip from the Colab file browser.')"
    ])
]

# ==============================================================================
# NOTEBOOK 3: VOICE WAVLM-SV (FULL + 6S SEGMENT MEAN/STD)
# ==============================================================================
cells_wavlm = [
    md_cell([
        "# 🎙️ FLAG 2027: Voice Specialist 2 - WavLM Large SV (Colab GPU)",
        "This notebook extracts **Microsoft WavLM-Large-SV (512-D)** embeddings with **Dual Mode**:",
        "1. **Full Utterance Embedding** (`full`)",
        "2. **6-Second Segmented Slicing** with Mean Pooling (`seg_mean`) and Std Pooling (`seg_std`)",
        "",
        "Tail logic: If remaining tail $\\le 8.0\\text{s}$, single segment. If $> 8.0\\text{s}$, sliding 6s window (3s stride) with final 6s tail anchor.",
        "Output is packaged into `wavlm_voice_embeddings.zip` for download."
    ]),
    code_cell([
        "# 1. Install Dependencies",
        "!pip install -q gdown transformers soundfile torchaudio tqdm pandas pyarrow",
        "!nvidia-smi"
    ]),
    code_cell([
        "# 2. Google Drive Links Configuration",
        "GDRIVE_DEV_SET = '10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g'",
        "GDRIVE_TRAIN_SET = '1zMhI7afifY7HiU6kHRg22e2YzNSk_Q3R'",
        "GDRIVE_AUGMENTED_VOICES = '1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H'",
        "",
        "import os, gdown, zipfile",
        "os.makedirs('data', exist_ok=True)",
        "",
        "print('Downloading train_set.zip...')",
        "gdown.download(id=GDRIVE_TRAIN_SET, output='data/train_set.zip', quiet=False)",
        "!unzip -q data/train_set.zip -d data/train_set",
        "",
        "print('Downloading dev_set.zip...')",
        "gdown.download(id=GDRIVE_DEV_SET, output='data/dev_set.zip', quiet=False)",
        "!unzip -q data/dev_set.zip -d data/dev_set",
        "",
        "if GDRIVE_AUGMENTED_VOICES:",
        "    print('Downloading augmented_voices.zip...')",
        "    if 'id=' in GDRIVE_AUGMENTED_VOICES or '/d/' in GDRIVE_AUGMENTED_VOICES:",
        "        gdown.download(url=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False, fuzzy=True)",
        "    else:",
        "        gdown.download(id=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False)",
        "    !unzip -q data/augmented_voices.zip -d data/augmented_voices"
    ]),
    code_cell([
        "# 3. Load WavLM Model",
        "import torch, torchaudio, soundfile as sf, numpy as np, pandas as pd, glob",
        "from tqdm import tqdm",
        "from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector",
        "",
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "print('Compute device:', device)",
        "model_id = 'microsoft/wavlm-base-plus-sv' # Or 'microsoft/wavlm-large' with custom pooling",
        "feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)",
        "wavlm_model = WavLMForXVector.from_pretrained(model_id).eval().to(device)",
        "print('[+] WavLM-SV Model Ready!')"
    ]),
    code_cell([
        "# 4. Dual Embedding Extraction Logic (Full + 6s Slices with Dynamic Tail)",
        "TARGET_SR = 16000",
        "WIN_SEC = 6.0",
        "STRIDE_SEC = 3.0",
        "TAIL_THRESHOLD = 8.0",
        "",
        "def slice_waveform(wav_tensor, sr=16000):",
        "    total_sec = wav_tensor.shape[-1] / sr",
        "    if total_sec <= TAIL_THRESHOLD:",
        "        return [wav_tensor]",
        "    ",
        "    win_len = int(WIN_SEC * sr)",
        "    stride_len = int(STRIDE_SEC * sr)",
        "    total_len = wav_tensor.shape[-1]",
        "    ",
        "    chunks = []",
        "    start = 0",
        "    while start + win_len <= total_len:",
        "        chunks.append(wav_tensor[..., start:start+win_len])",
        "        start += stride_len",
        "        ",
        "    if start < total_len and total_len >= win_len:",
        "        chunks.append(wav_tensor[..., total_len - win_len:total_len])",
        "    return chunks",
        "",
        "def encode_wav(tensor):",
        "    inp = feature_extractor(tensor.squeeze().cpu().numpy(), sampling_rate=TARGET_SR, return_tensors='pt').to(device)",
        "    with torch.no_grad():",
        "        emb = wavlm_model(**inp).embeddings.squeeze().cpu().numpy()",
        "        emb = emb / (np.linalg.norm(emb) + 1e-12)",
        "    return emb",
        "",
        "def extract_wavlm_dual(audio_paths, desc=''):",
        "    records_full, records_mean, records_std = {}, {}, {}",
        "    for p in tqdm(audio_paths, desc=desc):",
        "        fid = os.path.basename(p)",
        "        try:",
        "            wav, sr = torchaudio.load(p)",
        "            if wav.shape[0] > 1:",
        "                wav = wav.mean(dim=0, keepdim=True)",
        "            if sr != TARGET_SR:",
        "                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)",
        "            ",
        "            # 1. Full Utterance",
        "            records_full[fid] = encode_wav(wav)",
        "            ",
        "            # 2. 6s Segments",
        "            chunks = slice_waveform(wav, TARGET_SR)",
        "            chunk_embs = [encode_wav(c) for c in chunks]",
        "            chunk_embs = np.array(chunk_embs)",
        "            ",
        "            # Mean & Std Pooling",
        "            records_mean[fid] = chunk_embs.mean(axis=0)",
        "            records_std[fid] = chunk_embs.std(axis=0) if len(chunk_embs) > 1 else np.zeros_like(chunk_embs[0])",
        "        except Exception as e:",
        "            print(f'Error {fid}: {e}')",
        "    return records_full, records_mean, records_std"
    ]),
    code_cell([
        "# 5. Run Extraction and Save Files",
        "os.makedirs('embeddings/wavlm', exist_ok=True)",
        "",
        "# A. Dev Voices",
        "dev_wavs = sorted(glob.glob('data/dev_set/**/voices/*.wav', recursive=True))",
        "f_dev, m_dev, s_dev = extract_wavlm_dual(dev_wavs, 'Dev Voices')",
        "pd.DataFrame.from_dict(f_dev, orient='index').to_parquet('embeddings/wavlm/wavlm_dev_full.parquet')",
        "pd.DataFrame.from_dict(m_dev, orient='index').to_parquet('embeddings/wavlm/wavlm_dev_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_dev, orient='index').to_parquet('embeddings/wavlm/wavlm_dev_seg_std.parquet')",
        "",
        "# B. Train Real Voices",
        "train_real = sorted(glob.glob('data/train_set/train_set/voices/**/*.wav', recursive=True))",
        "f_tr, m_tr, s_tr = extract_wavlm_dual(train_real, 'Train Real Voices')",
        "pd.DataFrame.from_dict(f_tr, orient='index').to_parquet('embeddings/wavlm/wavlm_train_full.parquet')",
        "pd.DataFrame.from_dict(m_tr, orient='index').to_parquet('embeddings/wavlm/wavlm_train_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_tr, orient='index').to_parquet('embeddings/wavlm/wavlm_train_seg_std.parquet')",
        "",
        "# C. Train Augmented Voices (if available)",
        "if os.path.exists('data/augmented_voices'):",
        "    aug_wavs = sorted(glob.glob('data/augmented_voices/**/*.wav', recursive=True))",
        "    f_aug, m_aug, s_aug = extract_wavlm_dual(aug_wavs, 'Train Augmented Voices')",
        "    pd.DataFrame.from_dict(f_aug, orient='index').to_parquet('embeddings/wavlm/wavlm_aug_full.parquet')",
        "    pd.DataFrame.from_dict(m_aug, orient='index').to_parquet('embeddings/wavlm/wavlm_aug_seg_mean.parquet')",
        "    pd.DataFrame.from_dict(s_aug, orient='index').to_parquet('embeddings/wavlm/wavlm_aug_seg_std.parquet')",
        "",
        "!zip -r -q wavlm_voice_embeddings.zip embeddings/wavlm",
        "print('[+] Complete! Download wavlm_voice_embeddings.zip from the Colab file browser.')"
    ])
]

# ==============================================================================
# NOTEBOOK 4: VOICE WESPEAKER RESNET-293 LM (FULL + 6S SEGMENT MEAN/STD)
# ==============================================================================
cells_wespeaker = [
    md_cell([
        "# 🎙️ FLAG 2027: Voice Specialist 3 - WeSpeaker ResNet-293 LM (Colab GPU)",
        "This notebook extracts **WeSpeaker ResNet-293 LM (256-D)** via ONNX Runtime GPU with **Dual Mode**:",
        "1. **Full Utterance Embedding** (`full`)",
        "2. **6-Second Segmented Slicing** with Mean Pooling (`seg_mean`) and Std Pooling (`seg_std`)",
        "",
        "Tail logic: If remaining tail $\\le 8.0\\text{s}$, single segment. If $> 8.0\\text{s}$, sliding 6s window (3s stride) with final 6s tail anchor.",
        "Output is packaged into `wespeaker_voice_embeddings.zip` for download."
    ]),
    code_cell([
        "# 1. Install Dependencies",
        "!pip install -q gdown onnxruntime-gpu soundfile torchaudio tqdm pandas pyarrow huggingface_hub",
        "!nvidia-smi"
    ]),
    code_cell([
        "# 2. Google Drive Links Configuration",
        "GDRIVE_DEV_SET = '10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g'",
        "GDRIVE_TRAIN_SET = '1zMhI7afifY7HiU6kHRg22e2YzNSk_Q3R'",
        "GDRIVE_AUGMENTED_VOICES = '1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H'",
        "",
        "import os, gdown, zipfile",
        "os.makedirs('data', exist_ok=True)",
        "",
        "print('Downloading train_set.zip...')",
        "gdown.download(id=GDRIVE_TRAIN_SET, output='data/train_set.zip', quiet=False)",
        "!unzip -q data/train_set.zip -d data/train_set",
        "",
        "print('Downloading dev_set.zip...')",
        "gdown.download(id=GDRIVE_DEV_SET, output='data/dev_set.zip', quiet=False)",
        "!unzip -q data/dev_set.zip -d data/dev_set",
        "",
        "if GDRIVE_AUGMENTED_VOICES:",
        "    print('Downloading augmented_voices.zip...')",
        "    if 'id=' in GDRIVE_AUGMENTED_VOICES or '/d/' in GDRIVE_AUGMENTED_VOICES:",
        "        gdown.download(url=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False, fuzzy=True)",
        "    else:",
        "        gdown.download(id=GDRIVE_AUGMENTED_VOICES, output='data/augmented_voices.zip', quiet=False)",
        "    !unzip -q data/augmented_voices.zip -d data/augmented_voices"
    ]),
    code_cell([
        "# 3. Download and Load WeSpeaker ResNet-293 LM ONNX Model",
        "import os, urllib.request, torch, torchaudio, soundfile as sf, numpy as np, pandas as pd, glob",
        "import onnxruntime as ort",
        "from tqdm import tqdm",
        "",
        "onnx_url = 'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx'",
        "onnx_path = 'voxceleb_resnet293_LM.onnx'",
        "if not os.path.exists(onnx_path):",
        "    print('[*] Downloading WeSpeaker ResNet-293 ONNX model...')",
        "    urllib.request.urlretrieve(onnx_url, onnx_path)",
        "print(f'[+] ONNX Model Ready: {os.path.getsize(onnx_path):,} bytes')",
        "",
        "providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']",
        "ort_session = ort.InferenceSession(onnx_path, providers=providers)",
        "print(f'[+] WeSpeaker Active Providers: {ort_session.get_providers()}')"
    ]),
    code_cell([
        "# 4. Feature Extraction Engine (80-dim Kaldi Fbank -> ONNX)",
        "TARGET_SR = 16000",
        "WIN_SEC = 6.0",
        "STRIDE_SEC = 3.0",
        "TAIL_THRESHOLD = 8.0",
        "",
        "def compute_fbank(wav_tensor, sr=16000):",
        "    # 80-dim fbank matching WeSpeaker standard",
        "    t_wav = wav_tensor * (1 << 15)",
        "    fb = torchaudio.compliance.kaldi.fbank(t_wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=sr)",
        "    fb = fb - fb.mean(dim=0, keepdim=True)",
        "    return fb.unsqueeze(0).numpy().astype(np.float32)",
        "",
        "def infer_wespeaker(wav_tensor, sr=16000):",
        "    fb = compute_fbank(wav_tensor, sr)",
        "    inputs = {ort_session.get_inputs()[0].name: fb}",
        "    emb = ort_session.run(None, inputs)[0].squeeze()",
        "    return emb / (np.linalg.norm(emb) + 1e-12)",
        "",
        "def slice_waveform(wav_tensor, sr=16000):",
        "    total_sec = wav_tensor.shape[-1] / sr",
        "    if total_sec <= TAIL_THRESHOLD:",
        "        return [wav_tensor]",
        "    win_len = int(WIN_SEC * sr)",
        "    stride_len = int(STRIDE_SEC * sr)",
        "    total_len = wav_tensor.shape[-1]",
        "    chunks = []",
        "    start = 0",
        "    while start + win_len <= total_len:",
        "        chunks.append(wav_tensor[..., start:start+win_len])",
        "        start += stride_len",
        "    if start < total_len and total_len >= win_len:",
        "        chunks.append(wav_tensor[..., total_len - win_len:total_len])",
        "    return chunks",
        "",
        "def extract_wespeaker_dual(audio_paths, desc=''):",
        "    records_full, records_mean, records_std = {}, {}, {}",
        "    for p in tqdm(audio_paths, desc=desc):",
        "        fid = os.path.basename(p)",
        "        try:",
        "            wav, sr = torchaudio.load(p)",
        "            if wav.shape[0] > 1:",
        "                wav = wav.mean(dim=0, keepdim=True)",
        "            if sr != TARGET_SR:",
        "                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)",
        "            ",
        "            # 1. Full Utterance",
        "            records_full[fid] = infer_wespeaker(wav, TARGET_SR)",
        "            ",
        "            # 2. Segments",
        "            chunks = slice_waveform(wav, TARGET_SR)",
        "            chunk_embs = [infer_wespeaker(c, TARGET_SR) for c in chunks]",
        "            chunk_embs = np.array(chunk_embs)",
        "            ",
        "            records_mean[fid] = chunk_embs.mean(axis=0)",
        "            records_std[fid] = chunk_embs.std(axis=0) if len(chunk_embs) > 1 else np.zeros_like(chunk_embs[0])",
        "        except Exception as e:",
        "            print(f'Error {fid}: {e}')",
        "    return records_full, records_mean, records_std"
    ]),
    code_cell([
        "# 5. Run Extraction and Save Files",
        "os.makedirs('embeddings/wespeaker', exist_ok=True)",
        "",
        "# A. Dev Voices",
        "dev_wavs = sorted(glob.glob('data/dev_set/**/voices/*.wav', recursive=True))",
        "f_dev, m_dev, s_dev = extract_wespeaker_dual(dev_wavs, 'Dev Voices')",
        "pd.DataFrame.from_dict(f_dev, orient='index').to_parquet('embeddings/wespeaker/wespeaker_dev_full.parquet')",
        "pd.DataFrame.from_dict(m_dev, orient='index').to_parquet('embeddings/wespeaker/wespeaker_dev_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_dev, orient='index').to_parquet('embeddings/wespeaker/wespeaker_dev_seg_std.parquet')",
        "",
        "# B. Train Real Voices",
        "train_real = sorted(glob.glob('data/train_set/train_set/voices/**/*.wav', recursive=True))",
        "f_tr, m_tr, s_tr = extract_wespeaker_dual(train_real, 'Train Real Voices')",
        "pd.DataFrame.from_dict(f_tr, orient='index').to_parquet('embeddings/wespeaker/wespeaker_train_full.parquet')",
        "pd.DataFrame.from_dict(m_tr, orient='index').to_parquet('embeddings/wespeaker/wespeaker_train_seg_mean.parquet')",
        "pd.DataFrame.from_dict(s_tr, orient='index').to_parquet('embeddings/wespeaker/wespeaker_train_seg_std.parquet')",
        "",
        "# C. Train Augmented Voices (if available)",
        "if os.path.exists('data/augmented_voices'):",
        "    aug_wavs = sorted(glob.glob('data/augmented_voices/**/*.wav', recursive=True))",
        "    f_aug, m_aug, s_aug = extract_wespeaker_dual(aug_wavs, 'Train Augmented Voices')",
        "    pd.DataFrame.from_dict(f_aug, orient='index').to_parquet('embeddings/wespeaker/wespeaker_aug_full.parquet')",
        "    pd.DataFrame.from_dict(m_aug, orient='index').to_parquet('embeddings/wespeaker/wespeaker_aug_seg_mean.parquet')",
        "    pd.DataFrame.from_dict(s_aug, orient='index').to_parquet('embeddings/wespeaker/wespeaker_aug_seg_std.parquet')",
        "",
        "!zip -r -q wespeaker_voice_embeddings.zip embeddings/wespeaker",
        "print('[+] Complete! Download wespeaker_voice_embeddings.zip from the Colab file browser.')"
    ])
]

# Write all notebooks
nb1_path = OUT_DIR / "1_extract_faces_colab.ipynb"
with open(nb1_path, "w", encoding="utf-8") as f:
    json.dump(make_notebook(cells_face), f, indent=2)

nb2_path = OUT_DIR / "2_extract_voice_ecapa_colab.ipynb"
with open(nb2_path, "w", encoding="utf-8") as f:
    json.dump(make_notebook(cells_ecapa), f, indent=2)

nb3_path = OUT_DIR / "3_extract_voice_wavlm_colab.ipynb"
with open(nb3_path, "w", encoding="utf-8") as f:
    json.dump(make_notebook(cells_wavlm), f, indent=2)

nb4_path = OUT_DIR / "4_extract_voice_wespeaker_colab.ipynb"
with open(nb4_path, "w", encoding="utf-8") as f:
    json.dump(make_notebook(cells_wespeaker), f, indent=2)

print(f"[+] Successfully generated 4 modular notebooks in {OUT_DIR.resolve()}:")
print(f"  - {nb1_path.name}")
print(f"  - {nb2_path.name}")
print(f"  - {nb3_path.name}")
print(f"  - {nb4_path.name}")

