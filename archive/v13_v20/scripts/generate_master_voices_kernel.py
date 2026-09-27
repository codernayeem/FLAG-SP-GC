"""
Generator for Master Voice Embeddings Extraction Kernel on Kaggle GPU.
Uses gdown with Google Drive links (no Kaggle dataset dependencies).
Extracts SpeechBrain ECAPA-TDNN (192-D) and WeSpeaker ResNet-293 LM (256-D) via ONNX.
"""

import json
from pathlib import Path

out_dir = Path("master-embedding/codes/kaggle/gpu2_voices")
out_dir.mkdir(parents=True, exist_ok=True)

meta = {
    "id": "nayeem898/flag-master-extract-voices",
    "title": "FLAG Master Extract Voices",
    "code_file": "extract_voices_master.ipynb",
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
                "# Master Voice Embeddings Extraction\n",
                "Downloads original challenge dataset via gdown from Google Drive.\n",
                "Extracts SpeechBrain ECAPA-TDNN (192-D) and WeSpeaker ResNet-293 LM (256-D) across all Dev tracks."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Install dependencies\n",
                "!pip install -q gdown\n",
                "!pip install -q soundfile\n",
                "!pip install -q speechbrain\n",
                "!pip install -q onnxruntime-gpu huggingface_hub\n",
                "import os, sys, glob, zipfile, time, urllib.request\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import soundfile as sf\n",
                "import torch\n",
                "import torchaudio\n",
                "from speechbrain.inference.speaker import EncoderClassifier\n",
                "import onnxruntime as ort\n",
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
                "# Download dataset using gdown\n",
                "print('[*] Downloading dev_set.zip from Google Drive...')\n",
                "!gdown --id 10_yp9IlmglEvwXRcKV3Fv9bTATej4N7g -O dev_set.zip\n",
                "print('[*] Unzipping dev_set.zip...')\n",
                "!unzip -q -o dev_set.zip\n",
                "\n",
                "# Verify extracted structure\n",
                "dev_root = Path('gender').parent if Path('gender').exists() else Path('dev_set')\n",
                "if not Path('gender').exists() and Path('dev_set/gender').exists():\n",
                "    dev_root = Path('dev_set')\n",
                "else:\n",
                "    dev_root = Path('.')\n",
                "\n",
                "print(f'[+] Dev root verified at: {dev_root.resolve()}')\n",
                "txt_g_en = dev_root / 'gender/English_test.txt'\n",
                "txt_g_bn = dev_root / 'gender/Bangla_test.txt'\n",
                "txt_ng_en = dev_root / 'no_gender/English_test.txt'\n",
                "txt_ng_bn = dev_root / 'no_gender/Bangla_test.txt'\n",
                "\n",
                "for t in [txt_g_en, txt_g_bn, txt_ng_en, txt_ng_bn]:\n",
                "    assert t.exists(), f'Missing test manifest: {t}'\n",
                "    print(f'  [+] Found {t}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Initialize Models\n",
                "print('[*] Loading SpeechBrain ECAPA-TDNN...')\n",
                "ecapa_model = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': str(device)})\n",
                "\n",
                "print('[*] Downloading WeSpeaker ResNet-293 LM ONNX model...')\n",
                "onnx_url = 'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx'\n",
                "onnx_path = 'voxceleb_resnet293_LM.onnx'\n",
                "if not os.path.exists(onnx_path):\n",
                "    urllib.request.urlretrieve(onnx_url, onnx_path)\n",
                "print(f'[+] ONNX Model Ready: {os.path.getsize(onnx_path):,} bytes')\n",
                "\n",
                "providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']\n",
                "ort_session = ort.InferenceSession(onnx_path, providers=providers)\n",
                "print(f'[+] WeSpeaker ONNX Session initialized with: {ort_session.get_providers()}')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Feature Extraction Functions\n",
                "def extract_fbank_for_wespeaker(wav_path, sample_rate=16000):\n",
                "    y, sr = sf.read(str(wav_path), dtype='float32')\n",
                "    if len(y.shape) > 1:\n",
                "        y = y.mean(axis=1)\n",
                "    if sr != sample_rate:\n",
                "        t_y = torch.from_numpy(y).unsqueeze(0)\n",
                "        t_y = torchaudio.functional.resample(t_y, sr, sample_rate)\n",
                "        y = t_y.squeeze(0).numpy()\n",
                "    # 80-dim fbank\n",
                "    t_wav = torch.from_numpy(y).unsqueeze(0) * (1 << 15)\n",
                "    fb = torchaudio.compliance.kaldi.fbank(t_wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=sample_rate)\n",
                "    fb = fb - fb.mean(dim=0, keepdim=True)\n",
                "    return fb.unsqueeze(0).numpy().astype(np.float32)\n",
                "\n",
                "out_dir = Path('extracted_voices')\n",
                "out_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "tasks = [\n",
                "    ('dev_gender_English', 'gender', txt_g_en),\n",
                "    ('dev_gender_Bangla', 'gender', txt_g_bn),\n",
                "    ('dev_no_gender_English', 'no_gender', txt_ng_en),\n",
                "    ('dev_no_gender_Bangla', 'no_gender', txt_ng_bn),\n",
                "]\n",
                "\n",
                "for name, track, txt_path in tasks:\n",
                "    print(f'\\n[*] Extracting Voice Embeddings for {name}...')\n",
                "    with open(txt_path) as fp:\n",
                "        lines = [l.strip().split() for l in fp if l.strip()]\n",
                "    \n",
                "    pair_ids = [l[0] for l in lines]\n",
                "    wav_paths = [dev_root / track / l[1] for l in lines]\n",
                "    \n",
                "    ecapa_embs = []\n",
                "    wespeaker_embs = []\n",
                "    \n",
                "    for p in wav_paths:\n",
                "        if p.exists():\n",
                "            # 1. ECAPA\n",
                "            signal, fs = torchaudio.load(str(p))\n",
                "            with torch.no_grad():\n",
                "                emb_e = ecapa_model.encode_batch(signal.to(device)).squeeze().cpu().numpy()\n",
                "                emb_e /= np.maximum(np.linalg.norm(emb_e), 1e-12)\n",
                "                ecapa_embs.append(emb_e)\n",
                "            \n",
                "            # 2. WeSpeaker ResNet-293\n",
                "            try:\n",
                "                feats = extract_fbank_for_wespeaker(p)\n",
                "                ort_inputs = {ort_session.get_inputs()[0].name: feats}\n",
                "                emb_w = ort_session.run(None, ort_inputs)[0].squeeze()\n",
                "                emb_w /= np.maximum(np.linalg.norm(emb_w), 1e-12)\n",
                "                wespeaker_embs.append(emb_w)\n",
                "            except Exception as ex:\n",
                "                wespeaker_embs.append(np.zeros(256, dtype=np.float32))\n",
                "        else:\n",
                "            ecapa_embs.append(np.zeros(192, dtype=np.float32))\n",
                "            wespeaker_embs.append(np.zeros(256, dtype=np.float32))\n",
                "            \n",
                "    ecapa_embs = np.vstack(ecapa_embs)\n",
                "    wespeaker_embs = np.vstack(wespeaker_embs)\n",
                "    \n",
                "    df_e = pd.DataFrame(ecapa_embs)\n",
                "    df_e.insert(0, 'pair_id', pair_ids)\n",
                "    e_csv = out_dir / f'{name}_ecapa_sb_192d.csv'\n",
                "    df_e.to_csv(e_csv, index=False)\n",
                "    \n",
                "    df_w = pd.DataFrame(wespeaker_embs)\n",
                "    df_w.insert(0, 'pair_id', pair_ids)\n",
                "    w_csv = out_dir / f'{name}_wespeaker_r293_256d.csv'\n",
                "    df_w.to_csv(w_csv, index=False)\n",
                "    \n",
                "    print(f'  [+] Saved {e_csv.name} ({ecapa_embs.shape}) & {w_csv.name} ({wespeaker_embs.shape})')\n",
                "\n",
                "# Package Zip\n",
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

with open(out_dir / "extract_voices_master.ipynb", "w", encoding="utf-8") as fp:
    json.dump(nb, fp, indent=2)

print(f"[+] Successfully generated: {out_dir / 'extract_voices_master.ipynb'}")
