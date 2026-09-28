import json
from pathlib import Path

code_v1 = [
    "import os\n",
    "import sys\n",
    "import zipfile\n",
    "from pathlib import Path\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from scipy.stats import rankdata\n",
    "from sklearn.metrics import roc_curve\n",
    "\n",
    "# Dynamic dataset root locator\n",
    "DATA_DIR = None\n",
    "input_root = Path('/kaggle/input')\n",
    "if input_root.exists():\n",
    "    print('[*] Items in /kaggle/input:', [p.name for p in input_root.iterdir()])\n",
    "    for root, dirs, files in os.walk('/kaggle/input'):\n",
    "        if 'face' in dirs and 'voice' in dirs:\n",
    "            DATA_DIR = Path(root)\n",
    "            break\n",
    "\n",
    "if DATA_DIR is None:\n",
    "    for fallback in [Path('nym_data/kaggle_staging_embeddings'), Path('../nym_data/kaggle_staging_embeddings')]:\n",
    "        if fallback.exists():\n",
    "            DATA_DIR = fallback.resolve()\n",
    "            break\n",
    "\n",
    "assert DATA_DIR is not None, 'Dataset containing face and voice folders not found!'\n",
    "print(f'[OK] Found active dataset root at: {DATA_DIR}')\n"
]

code_v2 = [
    "import os\n",
    "import sys\n",
    "import zipfile\n",
    "from pathlib import Path\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from sklearn.metrics import roc_curve\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.nn.functional as F\n",
    "from torch.utils.data import Dataset, DataLoader\n",
    "\n",
    "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "print(f'[*] Using execution device: {DEVICE}')\n",
    "\n",
    "# Dynamic dataset root locator\n",
    "DATA_DIR = None\n",
    "input_root = Path('/kaggle/input')\n",
    "if input_root.exists():\n",
    "    print('[*] Items in /kaggle/input:', [p.name for p in input_root.iterdir()])\n",
    "    for root, dirs, files in os.walk('/kaggle/input'):\n",
    "        if 'face' in dirs and 'voice' in dirs:\n",
    "            DATA_DIR = Path(root)\n",
    "            break\n",
    "\n",
    "if DATA_DIR is None:\n",
    "    for fallback in [Path('nym_data/kaggle_staging_embeddings'), Path('../nym_data/kaggle_staging_embeddings')]:\n",
    "        if fallback.exists():\n",
    "            DATA_DIR = fallback.resolve()\n",
    "            break\n",
    "\n",
    "assert DATA_DIR is not None, 'Dataset containing face and voice folders not found!'\n",
    "print(f'[OK] Found active dataset root at: {DATA_DIR}')\n"
]

# Update nym_v1
p1 = Path('nym_v1/nym_v1_multispecialist_verifier.ipynb')
with open(p1, 'r', encoding='utf-8') as f:
    nb1 = json.load(f)
nb1['cells'][1]['source'] = code_v1
with open(p1, 'w', encoding='utf-8') as f:
    json.dump(nb1, f, indent=2)
print('Updated nym_v1 notebook.')

# Update nym_v2
p2 = Path('nym_v2/nym_v2_contrastive_metric_learning.ipynb')
with open(p2, 'r', encoding='utf-8') as f:
    nb2 = json.load(f)
nb2['cells'][1]['source'] = code_v2
with open(p2, 'w', encoding='utf-8') as f:
    json.dump(nb2, f, indent=2)
print('Updated nym_v2 notebook.')
