"""
Generator for Master Face Embeddings Extraction Kernel on Kaggle GPU.
Uses gdown with Google Drive links (no Kaggle dataset dependencies).
Extracts InceptionResNetV1 (512-D) and ArcFace Buffalo_L (512-D).
"""

import json
from pathlib import Path

out_dir = Path("master-embedding/codes/kaggle/gpu1_faces")
out_dir.mkdir(parents=True, exist_ok=True)

meta = {
    "id": "nayeem898/flag-master-extract-faces",
    "title": "FLAG Master Extract Faces",
    "code_file": "extract_faces_master.ipynb",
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
                "# Master Face Embeddings Extraction\n",
                "Downloads original challenge dataset via gdown from Google Drive.\n",
                "Extracts InceptionResNetV1 (512-D) and InsightFace ArcFace (512-D) across all Dev tracks."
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
                "!pip install -q --no-deps facenet-pytorch\n",
                "!pip install -q insightface onnxruntime-gpu\n",
                "import os, sys, glob, zipfile, time\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import torch\n",
                "from PIL import Image\n",
                "import torchvision.transforms as transforms\n",
                "from facenet_pytorch import InceptionResnetV1\n",
                "import insightface\n",
                "from insightface.app import FaceAnalysis\n",
                "import cv2\n",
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
                "print('[*] Initializing InceptionResnetV1 (VGGFace2)...')\n",
                "model_inc = InceptionResnetV1(pretrained='vggface2').eval().to(device)\n",
                "transform_inc = transforms.Compose([\n",
                "    transforms.Resize((160, 160)),\n",
                "    transforms.ToTensor(),\n",
                "    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])\n",
                "])\n",
                "\n",
                "print('[*] Initializing InsightFace ArcFace (buffalo_l w600k_r50)...')\n",
                "app_arc = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n",
                "app_arc.prepare(ctx_id=0, det_size=(640, 640))\n",
                "print('[+] Both Face Models Initialized Successfully!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Extraction Engine\n",
                "out_dir = Path('extracted_faces')\n",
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
                "    print(f'\\n[*] Extracting Face Embeddings for {name}...')\n",
                "    with open(txt_path) as fp:\n",
                "        lines = [l.strip().split() for l in fp if l.strip()]\n",
                "    \n",
                "    pair_ids = [l[0] for l in lines]\n",
                "    # line format: pair_id voice_path face_path\n",
                "    img_paths = [dev_root / track / l[2] for l in lines]\n",
                "    \n",
                "    inc_embs = []\n",
                "    arc_embs = []\n",
                "    \n",
                "    # 1. InceptionResNet-V1\n",
                "    bs = 64\n",
                "    for i in range(0, len(img_paths), bs):\n",
                "        batch_paths = img_paths[i:i+bs]\n",
                "        batch_tensors = [transform_inc(Image.open(p).convert('RGB')) for p in batch_paths]\n",
                "        with torch.no_grad():\n",
                "            feats = model_inc(torch.stack(batch_tensors).to(device)).cpu().numpy()\n",
                "            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)\n",
                "            inc_embs.append(feats)\n",
                "    inc_embs = np.vstack(inc_embs)\n",
                "    \n",
                "    # 2. InsightFace ArcFace (512-D)\n",
                "    for p in img_paths:\n",
                "        img = cv2.imread(str(p))\n",
                "        faces = app_arc.get(img)\n",
                "        if len(faces) > 0:\n",
                "            f = max(faces, key=lambda x: x.det_score)\n",
                "            emb = f.embedding\n",
                "            emb /= np.maximum(np.linalg.norm(emb), 1e-12)\n",
                "        else:\n",
                "            emb = np.zeros(512, dtype=np.float32)\n",
                "        arc_embs.append(emb)\n",
                "    arc_embs = np.vstack(arc_embs)\n",
                "    \n",
                "    # Save CSVs\n",
                "    df_inc = pd.DataFrame(inc_embs)\n",
                "    df_inc.insert(0, 'pair_id', pair_ids)\n",
                "    inc_csv = out_dir / f'{name}_inception_resnet_512d.csv'\n",
                "    df_inc.to_csv(inc_csv, index=False)\n",
                "    \n",
                "    df_arc = pd.DataFrame(arc_embs)\n",
                "    df_arc.insert(0, 'pair_id', pair_ids)\n",
                "    arc_csv = out_dir / f'{name}_arcface_buffalo_512d.csv'\n",
                "    df_arc.to_csv(arc_csv, index=False)\n",
                "    \n",
                "    print(f'  [+] Saved {inc_csv.name} ({inc_embs.shape}) & {arc_csv.name} ({arc_embs.shape})')\n",
                "\n",
                "# Package Zip\n",
                "zip_path = 'master_face_embeddings.zip'\n",
                "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                "    for f in out_dir.glob('*.csv'):\n",
                "        zf.write(f, f.name)\n",
                "print(f'\\n[+] Master Face Embeddings Package Built: {zip_path} ({os.path.getsize(zip_path):,} bytes)')"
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

with open(out_dir / "extract_faces_master.ipynb", "w", encoding="utf-8") as fp:
    json.dump(nb, fp, indent=2)

print(f"[+] Successfully generated: {out_dir / 'extract_faces_master.ipynb'}")
