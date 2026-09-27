"""
Generator for Master Face Embeddings Extraction on Kaggle GPU.
Downloads original dev_set, train_set, and newly uploaded augmented_faces from Google Drive.
Extracts InceptionResNetV1 (512-D) and InsightFace ArcFace (512-D) across Dev, Train Real, and Train Augmented faces.
Packs everything into master_face_embeddings.zip.
"""

import json
from pathlib import Path

out_dir = Path(__file__).resolve().parent / "kaggle/extract_faces"
out_dir.mkdir(parents=True, exist_ok=True)

meta = {
    "id": "nayeem898/flag-master-extract-faces",
    "title": "FLAG Master Extract Faces",
    "code_file": "extract_faces.ipynb",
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
                "# 🎭 FLAG 2027: Master Face Embeddings Extraction\n",
                "Downloads original challenge datasets + augmented face images from Google Drive via gdown.\n",
                "Extracts **InceptionResNetV1 (512-D)** and **InsightFace ArcFace Buffalo_L (512-D)** for:\n",
                "1. All Dev Tracks (`gender English`, `gender Bangla`, `no_gender English`, `no_gender Bangla`)\n",
                "2. Train Real Faces (6,485 images)\n",
                "3. Train Augmented Faces (19,455 images across `flip`, `blur`, `bright`)\n",
                "\n",
                "Zips all CSV embeddings into `master_face_embeddings.zip` for instant retrieval."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Install dependencies\n",
                "!pip install -q gdown\n",
                "!pip install -q --no-deps facenet-pytorch\n",
                "!pip install -q insightface onnxruntime-gpu tqdm\n",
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
                "GDRIVE_AUG_FACES = '1xqoviR9QyKY8whuI8eNpFJ0f-nuN-4RA'\n",
                "\n",
                "print('[*] Downloading dev_set.zip...')\n",
                "!gdown --id $GDRIVE_DEV -O dev_set.zip\n",
                "!unzip -q -o dev_set.zip\n",
                "\n",
                "print('[*] Downloading train_set.zip...')\n",
                "!gdown --id $GDRIVE_TRAIN -O train_set.zip\n",
                "!unzip -q -o train_set.zip\n",
                "\n",
                "print('[*] Downloading augmented_faces.zip...')\n",
                "!gdown --id $GDRIVE_AUG_FACES -O augmented_faces.zip\n",
                "!unzip -q -o augmented_faces.zip -d augmented_faces\n",
                "\n",
                "print('[+] All data archives extracted successfully!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Initialize Models\n",
                "print('[*] Initializing InceptionResnetV1 (VGGFace2)...')\n",
                "model_inc = InceptionResnetV1(pretrained='vggface2').eval().to(device)\n",
                "transform_inc = transforms.Compose([\n",
                "    transforms.Resize((160, 160)),\n",
                "    transforms.ToTensor(),\n",
                "    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])\n",
                "])\n",
                "\n",
                "print('[*] Initializing InsightFace ArcFace (buffalo_l)...')\n",
                "app_arc = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n",
                "app_arc.prepare(ctx_id=0, det_size=(320, 320))\n",
                "print('[+] Both Models Initialized Successfully!')"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Helper extraction function\n",
                "def extract_image_list(img_paths, batch_size=64):\n",
                "    # 1. InceptionResNet in Batches\n",
                "    inc_embs = []\n",
                "    for i in range(0, len(img_paths), batch_size):\n",
                "        batch_paths = img_paths[i:i+batch_size]\n",
                "        batch_tensors = []\n",
                "        for p in batch_paths:\n",
                "            try:\n",
                "                im = Image.open(p).convert('RGB')\n",
                "                batch_tensors.append(transform_inc(im))\n",
                "            except Exception:\n",
                "                batch_tensors.append(torch.zeros(3, 160, 160))\n",
                "        with torch.no_grad():\n",
                "            inp = torch.stack(batch_tensors).to(device)\n",
                "            feats = model_inc(inp).cpu().numpy()\n",
                "            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)\n",
                "            inc_embs.append(feats)\n",
                "    inc_embs = np.vstack(inc_embs)\n",
                "    \n",
                "    # 2. InsightFace ArcFace\n",
                "    arc_embs = []\n",
                "    for p in img_paths:\n",
                "        try:\n",
                "            im = cv2.imread(str(p))\n",
                "            faces = app_arc.get(im)\n",
                "            if len(faces) > 0:\n",
                "                f = max(faces, key=lambda x: x.det_score)\n",
                "                emb = f.embedding\n",
                "                emb /= np.maximum(np.linalg.norm(emb), 1e-12)\n",
                "            else:\n",
                "                emb = np.zeros(512, dtype=np.float32)\n",
                "        except Exception:\n",
                "            emb = np.zeros(512, dtype=np.float32)\n",
                "        arc_embs.append(emb)\n",
                "    arc_embs = np.vstack(arc_embs)\n",
                "    \n",
                "    return inc_embs, arc_embs"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Execute Extraction across Dev, Train Real, and Train Augmented\n",
                "out_dir = Path('extracted_faces')\n",
                "out_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "# Locate roots\n",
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
                "    img_paths = [base_dir / l[2] for l in lines]\n",
                "    inc_embs, arc_embs = extract_image_list(img_paths)\n",
                "    \n",
                "    df_inc = pd.DataFrame(inc_embs)\n",
                "    df_inc.insert(0, 'pair_id', pair_ids)\n",
                "    df_inc.to_csv(out_dir / f'{name}_inception_resnet_512d.csv', index=False)\n",
                "    \n",
                "    df_arc = pd.DataFrame(arc_embs)\n",
                "    df_arc.insert(0, 'pair_id', pair_ids)\n",
                "    df_arc.to_csv(out_dir / f'{name}_arcface_buffalo_512d.csv', index=False)\n",
                "    print(f'  [+] Saved {name} (shape: {inc_embs.shape})')\n",
                "\n",
                "# B. Train Real Task\n",
                "print('[*] Extracting Train Real Faces...')\n",
                "train_manifest = train_root / 'train_English.txt'\n",
                "with open(train_manifest) as fp:\n",
                "    lines = [l.strip().split() for l in fp if l.strip()]\n",
                "pair_ids = [l[0] for l in lines]\n",
                "img_paths = [train_root / l[2] for l in lines]\n",
                "inc_embs, arc_embs = extract_image_list(img_paths)\n",
                "\n",
                "df_inc = pd.DataFrame(inc_embs)\n",
                "df_inc.insert(0, 'pair_id', pair_ids)\n",
                "df_inc.to_csv(out_dir / 'train_real_inception_resnet_512d.csv', index=False)\n",
                "\n",
                "df_arc = pd.DataFrame(arc_embs)\n",
                "df_arc.insert(0, 'pair_id', pair_ids)\n",
                "df_arc.to_csv(out_dir / 'train_real_arcface_buffalo_512d.csv', index=False)\n",
                "print(f'  [+] Saved Train Real (shape: {inc_embs.shape})')\n",
                "\n",
                "# C. Train Augmented Tasks (flip, blur, bright)\n",
                "for variant in ['flip', 'blur', 'bright']:\n",
                "    print(f'[*] Extracting Train Augmented ({variant})...')\n",
                "    aug_base = Path('augmented_faces') / variant\n",
                "    if not aug_base.exists():\n",
                "        aug_base = Path('augmented_faces')\n",
                "    aug_paths = [aug_base / l[2] for l in lines]\n",
                "    inc_embs, arc_embs = extract_image_list(aug_paths)\n",
                "    \n",
                "    df_inc = pd.DataFrame(inc_embs)\n",
                "    df_inc.insert(0, 'pair_id', pair_ids)\n",
                "    df_inc.to_csv(out_dir / f'train_aug_{variant}_inception_resnet_512d.csv', index=False)\n",
                "    \n",
                "    df_arc = pd.DataFrame(arc_embs)\n",
                "    df_arc.insert(0, 'pair_id', pair_ids)\n",
                "    df_arc.to_csv(out_dir / f'train_aug_{variant}_arcface_buffalo_512d.csv', index=False)\n",
                "    print(f'  [+] Saved Train Augmented {variant} (shape: {inc_embs.shape})')\n",
                "\n",
                "# Package everything into master_face_embeddings.zip\n",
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

with open(out_dir / "extract_faces.ipynb", "w", encoding="utf-8") as fp:
    json.dump(nb, fp, indent=2)

print(f"[+] Successfully generated: {out_dir / 'extract_faces.ipynb'}")
