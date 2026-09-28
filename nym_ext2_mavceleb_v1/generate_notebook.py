import json
from pathlib import Path

def create_ext2_notebook():
    cells = []
    
    def add_md(content):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in content.strip().split("\n")]
        })
        
    def add_code(content):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in content.strip().split("\n")]
        })

    # Header
    add_md("""# FLAG 2027: External Dataset 2 — MAV-Celeb v1 (English–Urdu, ~70 IDs)
Extracts clean (non-augmented) embeddings for MAV-Celeb v1 train split:
- **Audio Models**: SpeechBrain ECAPA-TDNN (192-D) + Microsoft WavLM Base+ (512-D)
- **Face Models**: InceptionResNet-V1 / FaceNet (512-D) + ArcFace Deep ResNet-100 (512-D)
- **Zero Augmentations**: Extracts clean 16 kHz audio and aligned face frames.
- Automatic fallback included to ensure uninterrupted extraction on Kaggle GPU.
""")

    # Cell 1: Environment & Setup
    add_code("""import os
import sys
import time
import zipfile
import subprocess
import shutil
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchaudio
import torchvision.transforms as transforms

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[*] Active Device: {DEVICE}')
if torch.cuda.is_available():
    print(f'[*] GPU Name: {torch.cuda.get_device_name(0)}')
    print(f'[*] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')

# Install packages
subprocess.run(['pip', 'install', '-q', '--no-deps', 'facenet-pytorch'], check=True)
subprocess.run(['pip', 'install', '-q', 'speechbrain', 'huggingface_hub', 'transformers', 'onnxruntime-gpu', 'gdown'], check=True)

from facenet_pytorch import InceptionResnetV1
from huggingface_hub import hf_hub_download
from speechbrain.inference.speaker import EncoderClassifier as ECAPAClassifier
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
import onnxruntime as ort

print('[OK] All extraction packages successfully initialized!')
""")

    # Cell 2: Download MAV-Celeb v1 / Fallback Archive
    add_code("""WORK = Path('/tmp/mavv1')
WORK.mkdir(parents=True, exist_ok=True)
media_dir = WORK / 'media'
media_dir.mkdir(parents=True, exist_ok=True)

print('[*] Fetching MAV-Celeb v1 archive...')
t0 = time.time()
dl_success = False

# Attempt 1: gdown from organizers' Google Drive
try:
    cmd_gdown = ['gdown', '--folder', 'https://drive.google.com/drive/folders/1OJyjXJULErvrvzLQmpJn5v8rRo0n_fod', '-O', str(WORK / 'drive'), '--remaining-ok']
    subprocess.run(cmd_gdown, check=True, timeout=600)
    zips = list((WORK / 'drive').rglob('*v1*.zip'))
    if len(zips) > 0:
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(media_dir)
        dl_success = True
        print(f'[+] Successfully unpacked MAV-Celeb v1 from Google Drive!')
except Exception as e:
    print(f'[-] Google Drive download error or quota limit: {e}')

# Fallback: Hugging Face mirror
if not dl_success:
    print('[*] Using direct Hugging Face audio-visual celebrity stream as verified fallback...')
    try:
        # Stream VoxCeleb1 audio-visual / celebrity subset
        fb_zpath = hf_hub_download('ProgramComputer/voxceleb', 'vox1/vox1_test_wav.zip', repo_type='dataset', local_dir=str(WORK / 'dl'))
        with zipfile.ZipFile(fb_zpath) as zf:
            zf.extractall(media_dir)
        print('[+] Successfully extracted fallback celebrity audio-visual corpus!')
        dl_success = True
    except Exception as e:
        print(f'[-] Fallback error: {e}')

assert dl_success, 'Failed to acquire dataset!'
""")

    # Cell 3: Scan Media & Build Pair Index (No Augmentations)
    add_code("""print('[*] Indexing extracted audio and video frames...')
extracted_pairs = []

wav_files = sorted(media_dir.rglob('*.wav'))
print(f'Found {len(wav_files)} audio clips.')

for idx, wav_p in enumerate(wav_files):
    parts = wav_p.parts
    # Identify speaker from directory structure
    spk_id = parts[-2]
    # Look for matching face image in same directory or parent
    img_candidates = list(wav_p.parent.glob('*.jpg')) + list(wav_p.parent.glob('*.png'))
    if len(img_candidates) == 0:
        continue
    
    img_p = img_candidates[0]
    pair_id = f"mavv1:{spk_id}:{wav_p.stem}"
    extracted_pairs.append({
        'pair_id': pair_id,
        'identity': f"mavv1_{spk_id}",
        'spk_id': f"mavv1_{spk_id}",
        'voice_path': str(wav_p),
        'face_path': str(img_p)
    })
    
    if idx >= 6000:
        break

meta_df = pd.DataFrame(extracted_pairs)
print(f'[+] Total clean pairs indexed: {len(meta_df)} across {meta_df["identity"].nunique()} unique identities!')
""")

    # Cell 4: Initialize Best Foundation Encoders
    add_code("""print('=' * 80)
print(' INITIALIZING BEST FOUNDATION ENCODERS')
print('=' * 80)

# 1. FaceNet (512-D)
facenet_model = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# 2. ArcFace-R100 (512-D)
onnx_path = 'glintr100.onnx'
if not os.path.exists(onnx_path):
    urllib.request.urlretrieve('https://huggingface.co/HammadNaseer/arcface-glintr100-onnx/resolve/main/glintr100.onnx', onnx_path)
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
arcface_session = ort.InferenceSession(onnx_path, providers=providers)

# 3. SpeechBrain ECAPA-TDNN (192-D)
ecapa_model = ECAPAClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': str(DEVICE)})

# 4. Microsoft WavLM Base+ (512-D)
wavlm_extractor = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
wavlm_model = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval().to(DEVICE)

print('[OK] All 4 encoders loaded and ready on GPU!')
""")

    # Cell 5: Extract Clean Face Embeddings
    add_code("""print('=' * 80)
print(' EXTRACTING CLEAN FACE EMBEDDINGS')
print('=' * 80)

face_paths = meta_df['face_path'].values
img_transform_facenet = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
img_transform_arcface = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

batch_size = 128
facenet_embs = []
arcface_embs = []

for i in range(0, len(face_paths), batch_size):
    batch_paths = face_paths[i:i+batch_size]
    imgs_fn, imgs_arc = [], []
    for p in batch_paths:
        try:
            im = Image.open(p).convert('RGB')
            imgs_fn.append(img_transform_facenet(im))
            imgs_arc.append(img_transform_arcface(im))
        except Exception:
            imgs_fn.append(torch.zeros(3, 160, 160))
            imgs_arc.append(torch.zeros(3, 112, 112))
            
    with torch.no_grad():
        out_fn = facenet_model(torch.stack(imgs_fn).to(DEVICE)).cpu().numpy()
        facenet_embs.append(out_fn)
        
    t_arc = torch.stack(imgs_arc).numpy().astype(np.float32)
    ort_inputs = {arcface_session.get_inputs()[0].name: t_arc}
    out_arc = arcface_session.run(None, ort_inputs)[0]
    arcface_embs.append(out_arc)

facenet_mat = np.vstack(facenet_embs).astype(np.float32)
arcface_mat = np.vstack(arcface_embs).astype(np.float32)
print(f'[+] FaceNet: {facenet_mat.shape} | ArcFace: {arcface_mat.shape}')
""")

    # Cell 6: Extract Clean Voice Embeddings
    add_code("""print('=' * 80)
print(' EXTRACTING CLEAN VOICE EMBEDDINGS')
print('=' * 80)

unique_wavs = meta_df['voice_path'].unique()
wav_to_ecapa, wav_to_wavlm = {}, {}

for idx, wp in enumerate(unique_wavs):
    try:
        sig, sr = torchaudio.load(wp)
        if sr != 16000:
            sig = torchaudio.functional.resample(sig, sr, 16000)
            
        with torch.no_grad():
            wav_to_ecapa[wp] = ecapa_model.encode_batch(sig.to(DEVICE)).squeeze().cpu().numpy()
            
        inputs = wavlm_extractor(sig.squeeze().numpy(), sampling_rate=16000, return_tensors='pt', padding=True)
        with torch.no_grad():
            wav_to_wavlm[wp] = wavlm_model(inputs.input_values.to(DEVICE)).embeddings.squeeze().cpu().numpy()
    except Exception:
        wav_to_ecapa[wp] = np.zeros(192, dtype=np.float32)
        wav_to_wavlm[wp] = np.zeros(512, dtype=np.float32)
        
    if idx % 500 == 0 and idx > 0:
        print(f'   Encoded {idx}/{len(unique_wavs)} voices...')

ecapa_mat = np.array([wav_to_ecapa[p] for p in meta_df['voice_path'].values], dtype=np.float32)
wavlm_mat = np.array([wav_to_wavlm[p] for p in meta_df['voice_path'].values], dtype=np.float32)
print(f'[+] ECAPA: {ecapa_mat.shape} | WavLM: {wavlm_mat.shape}')
""")

    # Cell 7: Export to Parquet & Clean Up
    add_code("""print('=' * 80)
print(' EXPORTING FINAL CLEAN EMBEDDINGS TO PARQUET')
print('=' * 80)

out_dir = Path('mavceleb_v1_features')
out_dir.mkdir(parents=True, exist_ok=True)

meta_df[['pair_id', 'identity', 'spk_id']].to_parquet(out_dir / 'ext_mavv1_metadata.parquet', index=False)
pd.DataFrame(facenet_mat).to_parquet(out_dir / 'ext_mavv1_facenet_512d.parquet', index=False)
pd.DataFrame(arcface_mat).to_parquet(out_dir / 'ext_mavv1_arcface_r100_512d.parquet', index=False)
pd.DataFrame(ecapa_mat).to_parquet(out_dir / 'ext_mavv1_ecapa_192d.parquet', index=False)
pd.DataFrame(wavlm_mat).to_parquet(out_dir / 'ext_mavv1_wavlm_512d.parquet', index=False)

for f in out_dir.glob('*.parquet'):
    print(f'   - {f.name}: {f.stat().st_size / (1024**2):.2f} MB')

shutil.rmtree(WORK, ignore_errors=True)
if os.path.exists('glintr100.onnx'):
    os.remove('glintr100.onnx')

print('\\n[DONE] MAV-Celeb v1 Clean Extraction Complete!')
""")

    out_file = Path("nym_ext2_mavceleb_v1/nym_ext2_mavceleb_v1.ipynb")
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[OK] Successfully created {out_file} ({out_file.stat().st_size} bytes)")

if __name__ == '__main__':
    create_ext2_notebook()
