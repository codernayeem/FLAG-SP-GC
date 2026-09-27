import json
from pathlib import Path


def generate_face_extraction_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# FLAG 2027: High-Throughput Face Embedding Extraction (SOTA InceptionResnetV1)\n",
                    "- Extracts 512-D L2-normalized face embeddings from VGGFace2-pretrained InceptionResnetV1 (ArcFace backbone).\n",
                    "- Processes all 6,485 Train faces, 982 Dev English faces, and 1,468 Dev Bangla faces.\n",
                    "- Direct 1-to-1 drop-in replacement for the baseline 11-year-old VGGFace (4096-D)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Install facenet-pytorch with --no-deps to preserve Kaggle environment\n",
                    "!pip install -q --no-deps facenet-pytorch\n",
                    "print('[+] facenet-pytorch installed successfully!')"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import sys\n",
                    "import time\n",
                    "import zipfile\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "from PIL import Image\n",
                    "import torch\n",
                    "import torch.nn as nn\n",
                    "import torch.nn.functional as F\n",
                    "from torch.utils.data import Dataset, DataLoader\n",
                    "from torchvision import transforms\n",
                    "from facenet_pytorch import InceptionResnetV1\n",
                    "\n",
                    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                    "print(f'Device: {device}')\n",
                    "if torch.cuda.is_available():\n",
                    "    print(f'GPU: {torch.cuda.get_device_name(0)}')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Unpack zip files if present and build indexing table\n",
                    "input_base = Path('/kaggle/input')\n",
                    "print('Mounted inputs:')\n",
                    "for p in input_base.iterdir():\n",
                    "    print(f'  {p.name}')\n",
                    "\n",
                    "# If zip files exist, extract them to /tmp/flag_faces\n",
                    "work_faces = Path('/tmp/flag_faces')\n",
                    "work_faces.mkdir(parents=True, exist_ok=True)\n",
                    "zip_files = list(input_base.rglob('*.zip'))\n",
                    "print(f'Found {len(zip_files)} zip archives: {[z.name for z in zip_files]}')\n",
                    "for z in zip_files:\n",
                    "    print(f'  Unpacking {z.name}...')\n",
                    "    with zipfile.ZipFile(z, 'r') as zf:\n",
                    "        zf.extractall(work_faces)\n",
                    "\n",
                    "# Collect all JPGs from input mounts and extracted folder\n",
                    "all_jpgs = list(input_base.rglob('*.jpg')) + list(work_faces.rglob('*.jpg'))\n",
                    "print(f'[+] Total discoverable JPG face files: {len(all_jpgs)}')\n",
                    "\n",
                    "# Build high-performance lookup indexes\n",
                    "jpg_by_spk_file = {(p.parent.name, p.name): p for p in all_jpgs}\n",
                    "jpg_by_file = {p.name: p for p in all_jpgs}\n",
                    "print(f'[+] Indexed {len(jpg_by_spk_file)} (parent, file) entries and {len(jpg_by_file)} unique filenames.')\n",
                    "\n",
                    "def resolve_face_path(rel_str):\n",
                    "    p = Path(rel_str)\n",
                    "    fname = p.name\n",
                    "    parent = p.parent.name\n",
                    "    if (parent, fname) in jpg_by_spk_file:\n",
                    "        return jpg_by_spk_file[(parent, fname)]\n",
                    "    if fname in jpg_by_file:\n",
                    "        return jpg_by_file[fname]\n",
                    "    # Fallback to direct search\n",
                    "    matches = list(input_base.rglob(fname)) + list(work_faces.rglob(fname))\n",
                    "    if matches:\n",
                    "        return matches[0]\n",
                    "    raise FileNotFoundError(f'Cannot find face image for {rel_str}')\n",
                    "\n",
                    "# Locate metadata text files\n",
                    "train_txt = list(input_base.rglob('train_English.txt'))[0]\n",
                    "en_txt = list(input_base.rglob('English_test.txt'))[0]\n",
                    "bn_txt = list(input_base.rglob('Bangla_test.txt'))[0]\n",
                    "print(f'[+] Using train metadata: {train_txt}')\n",
                    "print(f'[+] Using English test metadata: {en_txt}')\n",
                    "print(f'[+] Using Bangla test metadata: {bn_txt}')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Setup Face Dataset and PyTorch DataLoader\n",
                    "class FaceImageDataset(Dataset):\n",
                    "    def __init__(self, file_paths, transform=None):\n",
                    "        self.file_paths = file_paths\n",
                    "        self.transform = transform\n",
                    "\n",
                    "    def __len__(self):\n",
                    "        return len(self.file_paths)\n",
                    "\n",
                    "    def __getitem__(self, idx):\n",
                    "        path = self.file_paths[idx]\n",
                    "        try:\n",
                    "            img = Image.open(path).convert('RGB')\n",
                    "        except Exception as e:\n",
                    "            print(f'Error reading {path}: {e}')\n",
                    "            img = Image.new('RGB', (160, 160), color=(128, 128, 128))\n",
                    "        if self.transform:\n",
                    "            img = self.transform(img)\n",
                    "        return img, str(path)\n",
                    "\n",
                    "preprocess = transforms.Compose([\n",
                    "    transforms.Resize((160, 160)),\n",
                    "    transforms.ToTensor(),\n",
                    "    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])\n",
                    "])\n",
                    "\n",
                    "# Load Model\n",
                    "print('Loading InceptionResnetV1(pretrained=\"vggface2\")...')\n",
                    "model = InceptionResnetV1(pretrained='vggface2').eval().to(device)\n",
                    "print('[+] Model loaded successfully!')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def extract_embeddings_for_paths(file_paths, batch_size=128):\n",
                    "    dataset = FaceImageDataset(file_paths, transform=preprocess)\n",
                    "    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)\n",
                    "    all_embs = []\n",
                    "    t0 = time.time()\n",
                    "    with torch.no_grad():\n",
                    "        for batch_idx, (imgs, paths) in enumerate(loader):\n",
                    "            imgs = imgs.to(device)\n",
                    "            with torch.cuda.amp.autocast():\n",
                    "                raw_embs = model(imgs)\n",
                    "                norm_embs = F.normalize(raw_embs, p=2, dim=1)\n",
                    "            all_embs.append(norm_embs.cpu().numpy().astype(np.float32))\n",
                    "            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):\n",
                    "                print(f'  Batch {batch_idx+1}/{len(loader)} done ({(batch_idx+1)*batch_size} faces)')\n",
                    "    elapsed = time.time() - t0\n",
                    "    embs_matrix = np.vstack(all_embs)\n",
                    "    print(f'Extracted {len(embs_matrix)} embeddings in {elapsed:.2f}s ({len(embs_matrix)/elapsed:.1f} faces/sec)')\n",
                    "    return embs_matrix\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Extract Train Faces (6,485 images in train_English.txt order)\n",
                    "train_paths = []\n",
                    "with open(train_txt, 'r') as fp:\n",
                    "    for line in fp:\n",
                    "        line = line.strip()\n",
                    "        if not line: continue\n",
                    "        parts = line.split()\n",
                    "        face_rel = parts[3] # faces/English/id028/00000.jpg\n",
                    "        train_paths.append(resolve_face_path(face_rel))\n",
                    "\n",
                    "print(f'Total train face paths: {len(train_paths)}')\n",
                    "train_embs = extract_embeddings_for_paths(train_paths)\n",
                    "print(f'Train embedding matrix shape: {train_embs.shape}')\n",
                    "\n",
                    "# Save to working directory (float32, no header)\n",
                    "out_train_csv = '/kaggle/working/train_English_faces_vggface2_512.csv'\n",
                    "pd.DataFrame(train_embs).to_csv(out_train_csv, header=False, index=False)\n",
                    "print(f'[+] Saved {out_train_csv} ({os.path.getsize(out_train_csv)/(1024*1024):.2f} MB)')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Extract Dev English Faces (982 test pairs in English_test.txt order)\n",
                    "en_paths = []\n",
                    "with open(en_txt, 'r') as fp:\n",
                    "    for line in fp:\n",
                    "        line = line.strip()\n",
                    "        if not line: continue\n",
                    "        parts = line.split()\n",
                    "        face_rel = parts[2] # English_test/faces/00000.jpg\n",
                    "        en_paths.append(resolve_face_path(face_rel))\n",
                    "\n",
                    "print(f'Total Dev English face paths: {len(en_paths)}')\n",
                    "en_embs = extract_embeddings_for_paths(en_paths)\n",
                    "print(f'Dev English embedding matrix shape: {en_embs.shape}')\n",
                    "\n",
                    "out_en_csv = '/kaggle/working/gender_English_test_faces_vggface2_512.csv'\n",
                    "pd.DataFrame(en_embs).to_csv(out_en_csv, header=False, index=False)\n",
                    "print(f'[+] Saved {out_en_csv} ({os.path.getsize(out_en_csv)/(1024*1024):.2f} MB)')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Extract Dev Bangla Faces (1,468 test pairs in Bangla_test.txt order)\n",
                    "bn_paths = []\n",
                    "with open(bn_txt, 'r') as fp:\n",
                    "    for line in fp:\n",
                    "        line = line.strip()\n",
                    "        if not line: continue\n",
                    "        parts = line.split()\n",
                    "        face_rel = parts[2] # Bangla_test/faces/00000.jpg\n",
                    "        bn_paths.append(resolve_face_path(face_rel))\n",
                    "\n",
                    "print(f'Total Dev Bangla face paths: {len(bn_paths)}')\n",
                    "bn_embs = extract_embeddings_for_paths(bn_paths)\n",
                    "print(f'Dev Bangla embedding matrix shape: {bn_embs.shape}')\n",
                    "\n",
                    "out_bn_csv = '/kaggle/working/gender_Bangla_test_faces_vggface2_512.csv'\n",
                    "pd.DataFrame(bn_embs).to_csv(out_bn_csv, header=False, index=False)\n",
                    "print(f'[+] Saved {out_bn_csv} ({os.path.getsize(out_bn_csv)/(1024*1024):.2f} MB)')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Verification and Quality Assurance\n",
                    "print('\\n' + '='*60)\n",
                    "print('FACE EMBEDDING EXTRACTION QA CHECK')\n",
                    "print('='*60)\n",
                    "for name, mat in [('Train Faces', train_embs), ('Dev English Faces', en_embs), ('Dev Bangla Faces', bn_embs)]:\n",
                    "    norms = np.linalg.norm(mat, axis=1)\n",
                    "    print(f'{name}: shape={mat.shape}, dtype={mat.dtype}, min_norm={norms.min():.4f}, max_norm={norms.max():.4f}')\n",
                    "    assert np.allclose(norms, 1.0, atol=1e-3), f'Normalization failed for {name}'\n",
                    "    assert not np.isnan(mat).any(), f'NaN values found in {name}'\n",
                    "print('[+] ALL FACE EMBEDDINGS EXTRACTED AND VALIDATED SUCCESSFULLY!')\n"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    return nb


def main():
    out_dir = Path("nayeem_v6_refined/extract_face_embeddings_kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = generate_face_extraction_notebook()
    with open(out_dir / "extract_face_embeddings.ipynb", "w", encoding="utf-8") as fp:
        json.dump(nb, fp, indent=2)

    meta = {
        "id": "nayeem898/flag-face-extract-gpu",
        "title": "FLAG Face Extract GPU",
        "code_file": "extract_face_embeddings.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [
            "nayeem898/flag-face-raw-images"
        ],
        "competition_sources": [],
        "kernel_sources": []
    }
    with open(out_dir / "kernel-metadata.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    print(f"[+] Face extraction notebook and metadata regenerated in {out_dir}")


if __name__ == "__main__":
    main()
