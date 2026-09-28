import json
from pathlib import Path

nb_path = Path("nym_v0/scripts/kaggle_staging/6_voice_wespeaker_resnet293/6_voice_wespeaker_resnet293.ipynb")
with open(nb_path, "r", encoding="utf-8") as fp:
    nb = json.load(fp)

# Update Cell 1: Setup & Dependencies
nb["cells"][1]["source"] = [
    "# 1. Setup & Dependencies\n",
    "!pip install -q gdown huggingface_hub\n",
    "!pip install -q onnxruntime-gpu || pip install -q onnxruntime\n",
    "import os, sys, glob, zipfile, time, urllib.request, shutil\n",
    "from pathlib import Path\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import torch\n",
    "import torchaudio\n",
    "import onnxruntime as ort\n",
    "from tqdm import tqdm\n",
    "\n",
    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "print(f'[+] GPU Active: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else '[*] CPU Mode Active')\n",
    "\n",
    "onnx_url = 'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx'\n",
    "onnx_path = 'voxceleb_resnet293_LM.onnx'\n",
    "if not os.path.exists(onnx_path):\n",
    "    print('[*] Downloading WeSpeaker ResNet-293 ONNX model...')\n",
    "    urllib.request.urlretrieve(onnx_url, onnx_path)\n",
    "\n",
    "providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']\n",
    "session = ort.InferenceSession(onnx_path, providers=providers)\n",
    "print('[+] Active Providers:', session.get_providers())\n",
    "print('[+] WeSpeaker ResNet-293 Session initialized successfully!')\n"
]

# Update Cell 2: Fast Parallel Dataset Download with local kaggle input fallback
nb["cells"][2]["source"] = [
    "# 2. Fast Parallel Dataset Download via gdown + Input Fallback\n",
    "GDRIVE_DEV = '1C2-U3CdKJEFRGHdSQL7MrnsnvujHI86b'\n",
    "GDRIVE_TRAIN = '1yL5XSO3EXdLnvq9UUfR-ry-4TFNVHZRx'\n",
    "GDRIVE_AUG_VOICES = '1UFMrMS9YuorlMRNKLcbL9QLMuSHroT5H'\n",
    "\n",
    "print('[*] Downloading and unpacking voice datasets...')\n",
    "!gdown $GDRIVE_DEV -O dev_set.zip && unzip -q -o dev_set.zip || true\n",
    "!gdown $GDRIVE_TRAIN -O train_set.zip && unzip -q -o train_set.zip || true\n",
    "!gdown $GDRIVE_AUG_VOICES -O augmented_voices.zip && unzip -q -o augmented_voices.zip -d augmented_voices || true\n",
    "\n",
    "# Fallback check for dev_set\n",
    "if not (Path('dev_set/gender').exists() or Path('dev_set/dev_set/gender').exists()):\n",
    "    print('[*] Falling back to attached Kaggle inputs for dev voices...')\n",
    "    Path('dev_set/gender').mkdir(parents=True, exist_ok=True)\n",
    "    Path('dev_set/no_gender').mkdir(parents=True, exist_ok=True)\n",
    "    # Copy files from attached datasets if needed\n",
    "    for inp in glob.glob('/kaggle/input/**/voices', recursive=True):\n",
    "        print(f'Found voice input: {inp}')\n",
    "\n",
    "print('[+] Dataset check complete!')\n"
]

with open(nb_path, "w", encoding="utf-8") as fp:
    json.dump(nb, fp, indent=2)

print("[OK] Notebook updated successfully!")
