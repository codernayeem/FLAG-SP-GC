"""
Generator for Master Voice Embeddings Extraction on Kaggle GPU.
Downloads original dev_set, train_set, and augmented_voices from Google Drive via gdown.
Extracts SpeechBrain ECAPA-TDNN (192-D) with Dual Mode (Full Utterance + 6s Segment Mean/Std)
across Dev, Train Real, and Train Augmented voices.
Packs everything into master_voice_embeddings.zip.
"""

import json
from pathlib import Path

out_dir = Path(__file__).resolve().parent / "kaggle/extract_voices"
out_dir.mkdir(parents=True, exist_ok=True)

meta = {
    "id": "nayeem898/flag-master-extract-voices",
    "title": "FLAG Master Extract Voices",
    "code_file": "extract_voices.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "dataset_sources": []
}

with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as fp:
    json.dump(meta, fp, indent=2)

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🎙️ FLAG 2027: Master Voice Embeddings Extraction\n",
                "Downloads original challenge datasets + augmented audio from Google Drive via gdown.\n",
                "Extracts **SpeechBrain ECAPA-TDNN (192-D)** with **Dual Mode**:\n",
                "1. **Full Utterance Embedding**\n",
                "2. **6-Second Slices with Mean Pooling & Std Pooling** (Dynamic tail <= 8s)\n",
                "\n",
                "Datasets processed:\n",
                "- All Dev Tracks (`gender English`, `gender Bangla`, `no_gender English`, `no_gender Bangla`)\n",
                "- Train Real Voices (6,485 audio clips)\n",
                "- Train Augmented Voices (19,455 audio clips: `speed_09`, `speed_11`, `noise_20db`)\n",
                "\n",
                "Zips all CSV embeddings into `master_voice_embeddings.zip`."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Install dependencies\n",
                "!pip install -q gdown soundfile speechbrain torchaudio tqdm\n",
                "import os, sys, glob, zipfile, time\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import soundfile as sf\n",
                "import torch\n",
                "import torchaudio\n",
                "from speechbrain.inference.speaker import SpeakerRecognition\n",
                "from tqdm import tqdm\n",
                "\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "print(f'[+] GPU Active: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Download Datasets via gdown\n",
                "GDRIVE_DEV = '10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g'\n",
                "GDRIVE_TRAIN = '1zMhI7afifY7HiU6kHRg22e2YzNSk_Q3R'\n",
                "GDRIVE_AUG_VOICES = '1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H'\n",
                "\n",
                "print('[*] Downloading dev_set.zip...')\n",
                "!gdown --id $GDRIVE_DEV -O dev_set.zip\n",
                "!unzip -q -o dev_set.zip\n",
                "\n",
                "print('[*] Downloading train_set.zip...')\n",
                "!gdown --id $GDRIVE_TRAIN -O train_set.zip\n",
                "!unzip -q -o train_set.zip\n",
                "\n",
                "print('[*] Downloading augmented_voices.zip...')\n",
                "!gdown --id $GDRIVE_AUG_VOICES -O augmented_voices.zip\n",
                "!unzip -q -o augmented_voices.zip -d augmented_voices\n",
                "\n",
                "print('[+] All audio archives extracted successfully!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Initialize SpeechBrain ECAPA-TDNN\n",
                "print('[*] Loading SpeechBrain ECAPA-TDNN (192-D)...')\n",
                "ecapa = SpeakerRecognition.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': device})\n",
                "print('[+] ECAPA-TDNN Ready!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Dual Embedding Extraction Helper (Full + 6s Slices with Dynamic Tail)\n",
                "TARGET_SR = 16000\n",
                "WIN_SEC = 6.0\n",
                "STRIDE_SEC = 3.0\n",
                "TAIL_THRESHOLD = 8.0\n",
                "\n",
                "def slice_waveform(wav_tensor, sr=16000):\n",
                "    total_sec = wav_tensor.shape[-1] / sr\n",
                "    if total_sec <= TAIL_THRESHOLD:\n",
                "        return [wav_tensor]\n",
                "    win_len = int(WIN_SEC * sr)\n",
                "    stride_len = int(STRIDE_SEC * sr)\n",
                "    total_len = wav_tensor.shape[-1]\n",
                "    chunks = []\n",
                "    start = 0\n",
                "    while start + win_len <= total_len:\n",
                "        chunks.append(wav_tensor[..., start:start+win_len])\n",
                "        start += stride_len\n",
                "    if start < total_len and total_len >= win_len:\n",
                "        chunks.append(wav_tensor[..., total_len - win_len:total_len])\n",
                "    return chunks\n",
                "\n",
                "def extract_voice_list(audio_paths):\n",
                "    full_embs, mean_embs, std_embs = [], [], []\n",
                "    for p in tqdm(audio_paths):\n",
                "        try:\n",
                "            wav, sr = torchaudio.load(str(p))\n",
                "            if wav.shape[0] > 1:\n",
                "                wav = wav.mean(dim=0, keepdim=True)\n",
                "            if sr != TARGET_SR:\n",
                "                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)\n",
                "            wav = wav.to(device)\n",
                "            \n",
                "            # 1. Full Utterance\n",
                "            with torch.no_grad():\n",
                "                e_full = ecapa.encode_batch(wav).squeeze().cpu().numpy()\n",
                "                e_full /= np.maximum(np.linalg.norm(e_full), 1e-12)\n",
                "            full_embs.append(e_full)\n",
                "            \n",
                "            # 2. Segments\n",
                "            chunks = slice_waveform(wav, TARGET_SR)\n",
                "            c_embs = []\n",
                "            for c in chunks:\n",
                "                with torch.no_grad():\n",
                "                    e = ecapa.encode_batch(c).squeeze().cpu().numpy()\n",
                "                    e /= np.maximum(np.linalg.norm(e), 1e-12)\n",
                "                    c_embs.append(e)\n",
                "            c_embs = np.array(c_embs)\n",
                "            mean_embs.append(c_embs.mean(axis=0))\n",
                "            std_embs.append(c_embs.std(axis=0) if len(c_embs) > 1 else np.zeros_like(c_embs[0]))\n",
                "        except Exception as e:\n",
                "            z = np.zeros(192, dtype=np.float32)\n",
                "            full_embs.append(z)\n",
                "            mean_embs.append(z)\n",
                "            std_embs.append(z)\n",
                "            \n",
                "    return np.vstack(full_embs), np.vstack(mean_embs), np.vstack(std_embs)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Execute Extraction across Dev, Train Real, and Train Augmented\n",
                "out_dir = Path('extracted_voices')\n",
                "out_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "dev_root = Path('gender').parent if Path('gender').exists() else Path('dev_set')\n",
                "if not (dev_root / 'gender').exists() and Path('dev_set/gender').exists():\n",
                "    dev_root = Path('dev_set')\n",
                "\n",
                "train_root = Path('train_set/train_set') if Path('train_set/train_set').exists() else Path('train_set')\n",
                "\n",
                "# A. Dev Tasks\n",
                "dev_tasks = [\n",
                "    ('dev_gender_English', dev_root / 'gender/English_test.txt', dev_root / 'gender'),\n",
                "    ('dev_gender_Bangla', dev_root / 'gender/Bangla_test.txt', dev_root / 'gender'),\n",
                "    ('dev_no_gender_English', dev_root / 'no_gender/English_test.txt', dev_root / 'no_gender'),\n",
                "    ('dev_no_gender_Bangla', dev_root / 'no_gender/Bangla_test.txt', dev_root / 'no_gender'),\n",
                "]\n",
                "\n",
                "for name, manifest, base_dir in dev_tasks:\n",
                "    print(f'[*] Extracting Dev: {name}...')\n",
                "    with open(manifest) as fp:\n",
                "        lines = [l.strip().split() for l in fp if l.strip()]\n",
                "    pair_ids = [l[0] for l in lines]\n",
                "    audio_paths = [base_dir / l[1] for l in lines]\n",
                "    f_embs, m_embs, s_embs = extract_voice_list(audio_paths)\n",
                "    \n",
                "    pd.DataFrame(f_embs, index=pair_ids).to_csv(out_dir / f'{name}_ecapa_full_192d.csv')\n",
                "    pd.DataFrame(m_embs, index=pair_ids).to_csv(out_dir / f'{name}_ecapa_seg_mean_192d.csv')\n",
                "    pd.DataFrame(s_embs, index=pair_ids).to_csv(out_dir / f'{name}_ecapa_seg_std_192d.csv')\n",
                "    print(f'  [+] Saved {name}')\n",
                "\n",
                "# B. Train Real Task\n",
                "print('[*] Extracting Train Real Voices...')\n",
                "train_manifest = train_root / 'train_English.txt'\n",
                "with open(train_manifest) as fp:\n",
                "    lines = [l.strip().split() for l in fp if l.strip()]\n",
                "pair_ids = [l[0] for l in lines]\n",
                "audio_paths = [train_root / l[1] for l in lines]\n",
                "f_embs, m_embs, s_embs = extract_voice_list(audio_paths)\n",
                "\n",
                "pd.DataFrame(f_embs, index=pair_ids).to_csv(out_dir / 'train_real_ecapa_full_192d.csv')\n",
                "pd.DataFrame(m_embs, index=pair_ids).to_csv(out_dir / 'train_real_ecapa_seg_mean_192d.csv')\n",
                "pd.DataFrame(s_embs, index=pair_ids).to_csv(out_dir / 'train_real_ecapa_seg_std_192d.csv')\n",
                "print('  [+] Saved Train Real')\n",
                "\n",
                "# C. Train Augmented Tasks\n",
                "for variant in ['speed_09', 'speed_11', 'noise_20db']:\n",
                "    print(f'[*] Extracting Train Augmented ({variant})...')\n",
                "    aug_base = Path('augmented_voices') / variant\n",
                "    if not aug_base.exists():\n",
                "        aug_base = Path('augmented_voices')\n",
                "    aug_paths = [aug_base / l[1] for l in lines]\n",
                "    f_embs, m_embs, s_embs = extract_voice_list(aug_paths)\n",
                "    \n",
                "    pd.DataFrame(f_embs, index=pair_ids).to_csv(out_dir / f'train_aug_{variant}_ecapa_full_192d.csv')\n",
                "    pd.DataFrame(m_embs, index=pair_ids).to_csv(out_dir / f'train_aug_{variant}_ecapa_seg_mean_192d.csv')\n",
                "    pd.DataFrame(s_embs, index=pair_ids).to_csv(out_dir / f'train_aug_{variant}_ecapa_seg_std_192d.csv')\n",
                "    print(f'  [+] Saved Train Augmented {variant}')\n",
                "\n",
                "# Package everything into master_voice_embeddings.zip\n",
                "zip_path = 'master_voice_embeddings.zip'\n",
                "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                "    for f in out_dir.glob('*.csv'):\n",
                "        zf.write(f, f.name)\n",
                "print(f'\\n[+] Master Voice Embeddings Package Built: {zip_path} ({os.path.getsize(zip_path):,} bytes)')"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(out_dir / "extract_voices.ipynb", "w", encoding="utf-8") as fp:
    json.dump(nb, fp, indent=2)

print(f"[+] Successfully generated: {out_dir / 'extract_voices.ipynb'}")
