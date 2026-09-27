import base64
import glob
import json
import subprocess
from pathlib import Path


def generate_face_smoke_notebook():
    # Grab 5 sample face images
    face_files = sorted(glob.glob("f:/FLAG-SP-GC/dataset/dev_set/gender/English_test/faces/*.jpg"))[:5]
    assert len(face_files) == 5, f"Expected 5 face files, found {len(face_files)}"

    b64_list = []
    for f in face_files:
        with open(f, "rb") as fp:
            b64_list.append(base64.b64encode(fp.read()).decode("utf-8"))

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# FLAG 2027: Face Embedding Model GPU Smoke Test (5 Faces)\n",
                    "- Evaluates SOTA PyTorch Face Encoder: `facenet-pytorch / InceptionResnetV1` (VGGFace2 Pretrained)\n",
                    "- Tests image decoding, preprocessing pipeline, forward pass, shape verification, and latency on GPU"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q --no-deps facenet-pytorch"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import io, time, base64\n",
                    "from PIL import Image\n",
                    "import numpy as np\n",
                    "import torch\n",
                    "import torch.nn.functional as F\n",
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
                    f"# Base64 encoded 5 sample faces from FLAG dataset\n",
                    f"b64_data = {repr(b64_list)}\n",
                    "\n",
                    "images = []\n",
                    "for i, b64_str in enumerate(b64_data):\n",
                    "    img_bytes = base64.b64decode(b64_str)\n",
                    "    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')\n",
                    "    images.append(img)\n",
                    "    print(f'Face {i}: size={img.size}, mode={img.mode}')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load Model and Run Smoke Test\n",
                    "print('Loading InceptionResnetV1(pretrained=\"vggface2\")...')\n",
                    "model = InceptionResnetV1(pretrained='vggface2').eval().to(device)\n",
                    "print('Model loaded successfully!')\n",
                    "\n",
                    "# Preprocessing standard for 160x160 FaceNet\n",
                    "preprocess = transforms.Compose([\n",
                    "    transforms.Resize((160, 160)),\n",
                    "    transforms.ToTensor(),\n",
                    "    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])\n",
                    "])\n",
                    "\n",
                    "tensors = [preprocess(img) for img in images]\n",
                    "batch = torch.stack(tensors).to(device)\n",
                    "print(f'Input batch tensor shape: {batch.shape}')\n",
                    "\n",
                    "t0 = time.time()\n",
                    "with torch.no_grad():\n",
                    "    raw_embs = model(batch)\n",
                    "    embs = F.normalize(raw_embs, p=2, dim=1)\n",
                    "gpu_time = (time.time() - t0) * 1000\n",
                    "\n",
                    "embs_np = embs.cpu().numpy()\n",
                    "norms = np.linalg.norm(embs_np, axis=1)\n",
                    "print(f'Extracted embedding matrix shape: {embs_np.shape}')\n",
                    "print(f'L2 norms (should all be 1.0): {np.round(norms, 4)}')\n",
                    "print(f'Total inference time for 5 faces on GPU: {gpu_time:.2f} ms ({5 / (gpu_time / 1000):.1f} faces/sec)')\n",
                    "\n",
                    "# Pairwise similarity matrix\n",
                    "sim_matrix = np.dot(embs_np, embs_np.T)\n",
                    "print('\\nPairwise Cosine Similarity Matrix (5x5):')\n",
                    "print(np.round(sim_matrix, 4))\n",
                    "\n",
                    "# Assertions\n",
                    "assert embs_np.shape == (5, 512), f'Shape mismatch: {embs_np.shape}'\n",
                    "assert np.allclose(norms, 1.0, atol=1e-4), 'Norm mismatch!'\n",
                    "print('\\n[+] SMOKE TEST PASSED! Face encoder is fully functional and ready for full extraction.')\n"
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
    kdir = Path("f:/FLAG-SP-GC/nayeem_v6_refined/smoke_test_face_kaggle")
    kdir.mkdir(parents=True, exist_ok=True)

    nb = generate_face_smoke_notebook()
    nb_path = kdir / "face_smoke_test.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    meta = {
        "id": "nayeem898/flag-face-smoke-test-gpu",
        "title": "FLAG Face Smoke Test GPU",
        "code_file": "face_smoke_test.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": []
    }
    meta_path = kdir / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Generated face smoke test notebook in: {kdir}")


if __name__ == "__main__":
    main()
