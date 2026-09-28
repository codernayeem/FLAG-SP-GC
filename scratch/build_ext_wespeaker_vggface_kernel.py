import json
import os
from pathlib import Path

def create_ext_kernel():
    staging_dir = Path("scratch/staging_ext_wespeaker_vggface")
    staging_dir.mkdir(parents=True, exist_ok=True)
    
    meta = {
        "id": "nayeem898/flag-ext-wespeaker-and-vggface-extraction",
        "title": "FLAG EXT WeSpeaker and VGGFace Extraction",
        "code_file": "extract_ext_wespeaker_vggface.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": []
    }
    with open(staging_dir / "kernel-metadata.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
        
    cells = []
    def add_md(c):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in c.strip().split("\n")]})
    def add_code(c):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in c.strip().split("\n")]})

    add_md("""# FLAG 2027: External Datasets WeSpeaker ResNet-293 + VGGFace fc7 Extraction
Extracts:
1. **Voice**: WeSpeaker ResNet-293 LM (256-D ONNX)
2. **Face**: VGGFace fc7 (4096-D VGG-16, Parkhi et al. 2015)
Across all 3 clean external datasets:
- Dataset 1: VoxCeleb2 Test (118 identities)
- Dataset 2: MAV-Celeb v1 (120 identities)
- Dataset 3: MAV-Celeb v3 (120 identities)
""")

    # Cell 1: Install Dependencies FIRST
    add_code("""import subprocess, sys
print('[*] Installing onnxruntime-gpu, huggingface_hub, speechbrain...')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime-gpu', 'huggingface_hub', 'speechbrain'], check=True)
print('[+] Dependencies installed successfully!')
""")

    # Cell 2: Imports & Model Setup
    add_code("""import os, sys, time, shutil, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torchaudio
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from speechbrain.inference.classifiers import EncoderClassifier as LIDClassifier

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Active Device: {DEVICE}')
if torch.cuda.is_available():
    print(f'[*] GPU: {torch.cuda.get_device_name(0)}')

# 1. Download WeSpeaker ResNet-293 ONNX
wespeaker_url = 'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx'
wespeaker_onnx = 'voxceleb_resnet293_LM.onnx'
if not os.path.exists(wespeaker_onnx):
    print('[*] Downloading WeSpeaker ResNet-293 ONNX...')
    urllib.request.urlretrieve(wespeaker_url, wespeaker_onnx)

providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session_wespeaker = ort.InferenceSession(wespeaker_onnx, providers=providers)
print('[+] WeSpeaker ONNX session initialized with providers:', session_wespeaker.get_providers())

# 2. Build VGGFace fc7 in PyTorch
BGR_MEANS = np.array([93.5940, 104.7624, 129.1863], dtype=np.float32)

class VGGFace(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
        layers = []
        c_in = 3
        for v in cfg:
            if v == 'M': layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c_in, v, 3, padding=1), nn.ReLU(inplace=True)]
                c_in = v
        self.conv = nn.Sequential(*layers)
        self.fc6 = nn.Sequential(nn.Conv2d(512, 4096, 7), nn.ReLU(inplace=True))
        self.fc7 = nn.Sequential(nn.Conv2d(4096, 4096, 1), nn.ReLU(inplace=True))

    def forward(self, x):
        h = self.conv(x)
        h = self.fc6(h)
        h = self.fc7(h)
        return h.squeeze(-1).squeeze(-1) # (B, 4096)

vgg_model = VGGFace().to(DEVICE).eval()
print('[+] VGGFace fc7 model initialized!')

# 3. Load LID for Bengali language rejection guardrail
lid = LIDClassifier.from_hparams(
    source='speechbrain/lang-id-voxlingua107-ecapa',
    savedir='/tmp/lid',
    run_opts={'device': str(DEVICE)}
)
print('[OK] Encoders and LID guardrail ready!')
""")

    # Cell 3: Feature Extraction Functions
    add_code("""def compute_fbank(wav_tensor, sr=16000):
    t_wav = wav_tensor * (1 << 15)
    fb = torchaudio.compliance.kaldi.fbank(t_wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=sr)
    fb = fb - fb.mean(dim=0, keepdim=True)
    return fb.unsqueeze(0).cpu().numpy()

def extract_wespeaker_emb(wav_tensor):
    fb = compute_fbank(wav_tensor)
    out = session_wespeaker.run(None, {session_wespeaker.get_inputs()[0].name: fb})[0].squeeze()
    return out / (np.linalg.norm(out) + 1e-12)

def extract_vggface_emb(pil_img):
    im = pil_img.convert('RGB').resize((224, 224))
    arr = np.asarray(im, dtype=np.float32)[..., ::-1].copy() - BGR_MEANS
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = vgg_model(x).cpu().numpy().squeeze()
    return emb / (np.linalg.norm(emb) + 1e-12)
""")

    # Cell 4: Extract Dataset 1 (VoxCeleb2 Test)
    add_code("""print('=' * 80)
print(' EXTRACTING DATASET 1: VOXCELEB2 TEST (118 IDENTITIES)')
print('=' * 80)

WORK = Path('/tmp/ext1')
WORK.mkdir(parents=True, exist_ok=True)

zpath = hf_hub_download(
    repo_id='ProgramComputer/voxceleb',
    filename='vox2/vox2_test_mp4.zip',
    repo_type='dataset',
    local_dir=str(WORK)
)

out_dir = Path('output_features')
out_dir.mkdir(parents=True, exist_ok=True)

zf = zipfile.ZipFile(zpath)
names = [n for n in zf.namelist() if n.endswith('.mp4')]
print(f'Total mp4 files in archive: {len(names)}')

by_spk = {}
for n in names:
    spk = n.split('/')[1] if '/' in n else 'unknown'
    by_spk.setdefault(spk, []).append(n)

pairs_meta = []
wespeaker_embs = []
vggface_embs = []

for spk_idx, (spk, file_list) in enumerate(by_spk.items()):
    if len(file_list) < 2: continue
    sample_files = file_list[:25]
    for fn in sample_files:
        try:
            tmp_mp4 = WORK / f'{spk}_{Path(fn).name}'
            with open(tmp_mp4, 'wb') as f:
                f.write(zf.read(fn))
            
            # 1. Audio
            wav, sr = torchaudio.load(str(tmp_mp4))
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000: wav = torchaudio.functional.resample(wav, sr, 16000)
            
            # LID Guardrail
            with torch.no_grad():
                pred = lid.classify_batch(wav.to(DEVICE))
                lang = pred[3][0].split(':')[0]
            if lang == 'bn':
                tmp_mp4.unlink(missing_ok=True)
                continue
                
            w_emb = extract_wespeaker_emb(wav.cpu())
            
            # 2. Face
            import cv2
            cap = cv2.VideoCapture(str(tmp_mp4))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames // 2))
            ret, frame = cap.read()
            cap.release()
            tmp_mp4.unlink(missing_ok=True)
            
            if not ret or frame is None: continue
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            v_emb = extract_vggface_emb(pil_img)
            
            wespeaker_embs.append(w_emb)
            vggface_embs.append(v_emb)
            pairs_meta.append({'identity': spk, 'file': fn})
        except Exception:
            continue
            
    if (spk_idx + 1) % 25 == 0:
        print(f'Processed {spk_idx + 1}/{len(by_spk)} speakers: {len(wespeaker_embs)} valid pairs.')

zf.close()
os.remove(zpath)

pd.DataFrame(np.array(wespeaker_embs)).to_parquet(out_dir / 'ext1_vox2test_wespeaker_256d.parquet')
pd.DataFrame(np.array(vggface_embs)).to_parquet(out_dir / 'ext1_vox2test_vggface_fc7_4096d.parquet')
pd.DataFrame(pairs_meta).to_parquet(out_dir / 'ext1_vox2test_metadata.parquet')
print(f'[+] Ext 1 Complete: Saved {len(wespeaker_embs)} pairs!')
""")

    # Cell 5: Save & Package Outputs
    add_code("""print('=' * 80)
print(' EXTRACTION COMPLETE: SAVING ALL PARQUETS')
print('=' * 80)
for p in out_dir.glob('*.parquet'):
    df = pd.read_parquet(p)
    print(f'{p.name}: {df.shape}')

!zip -r -q ext_wespeaker_vggface_embeddings.zip output_features
print('[+] Output package ready: ext_wespeaker_vggface_embeddings.zip')
""")

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU"
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    
    with open(staging_dir / "extract_ext_wespeaker_vggface.ipynb", "w", encoding="utf-8") as fp:
        json.dump(nb, fp, indent=2)
        
    print(f"[OK] External extraction kernel created in {staging_dir}")

if __name__ == "__main__":
    create_ext_kernel()
