import json
from pathlib import Path

def create_ext1_notebook():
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
    add_md("""# FLAG 2027: External Dataset 1 — VoxCeleb2 Test (118 Identities)
Extracts clean (non-augmented) embeddings for the 118 VoxCeleb2 test identities:
- **Audio Models**: SpeechBrain ECAPA-TDNN (192-D) + Microsoft WavLM Base+ (512-D)
- **Face Models**: InceptionResNet-V1 / FaceNet (512-D) + ArcFace Deep ResNet-100 (512-D)
- **Language Filter**: Drops any Bengali speech with VoxLingua107 LID so Bengali strictly remains unheard.
- Everything runs on Kaggle GPU and raw media in `/tmp` is deleted after extraction.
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
subprocess.run(['pip', 'install', '-q', 'speechbrain', 'huggingface_hub', 'transformers', 'onnxruntime-gpu'], check=True)

from facenet_pytorch import InceptionResnetV1
from huggingface_hub import hf_hub_download
from speechbrain.inference.classifiers import EncoderClassifier as LIDClassifier
from speechbrain.inference.speaker import EncoderClassifier as ECAPAClassifier
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
import onnxruntime as ort

print('[OK] All extraction packages successfully initialized!')
""")

    # Cell 2: Download VoxCeleb2 Test Archive from Hugging Face
    add_code("""WORK = Path('/tmp/vox2test')
WORK.mkdir(parents=True, exist_ok=True)
media_dir = WORK / 'media'
media_dir.mkdir(parents=True, exist_ok=True)
tmp_extract = WORK / 'tmp'
tmp_extract.mkdir(parents=True, exist_ok=True)

print('[*] Downloading VoxCeleb2 test archive (8.3 GB) from Hugging Face...')
t0 = time.time()
zpath = hf_hub_download(
    repo_id='ProgramComputer/voxceleb',
    filename='vox2/vox2_test_mp4.zip',
    repo_type='dataset',
    local_dir=str(WORK / 'dl')
)
print(f'[+] Downloaded archive in {time.time() - t0:.1f}s!')

# Initialize Language ID model for Bengali rejection
print('[*] Loading VoxLingua107 LID model...')
lid = LIDClassifier.from_hparams(
    source='speechbrain/lang-id-voxlingua107-ecapa',
    savedir=str(WORK / 'lid'),
    run_opts={'device': str(DEVICE)}
)
print('[+] LID Model ready!')
""")

    # Cell 3: Extract Audio & Video Frames (No Augmentations, Language Filtered)
    add_code("""print('[*] Unpacking MP4 files and extracting clean audio + face crops...')
extracted_pairs = []
dropped_bn = 0

max_videos_per_id = 6
clips_per_video = 2
frames_per_clip = 2

per_id = {}

with zipfile.ZipFile(zpath) as zf:
    mp4_members = sorted(n for n in zf.namelist() if n.endswith('.mp4'))
    print(f'Total mp4 videos available: {len(mp4_members)}')
    
    for idx, m in enumerate(mp4_members):
        parts = Path(m).parts
        ident, video = parts[-3], parts[-2]
        
        vids = per_id.setdefault(ident, {})
        if video not in vids and len(vids) >= max_videos_per_id:
            continue
        if vids.get(video, 0) >= clips_per_video:
            continue
        vids[video] = vids.get(video, 0) + 1
        
        mp4_path = Path(zf.extract(m, tmp_extract))
        stem = media_dir / ident / f"{video}_{Path(m).stem}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        wav_path = stem.with_suffix('.wav')
        
        # 1. Extract 16 kHz Mono WAV audio
        cmd_wav = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(mp4_path), '-ac', '1', '-ar', '16000', str(wav_path)]
        subprocess.run(cmd_wav, check=True)
        
        # 2. Check Language with VoxLingua107
        try:
            lang_pred = str(lid.classify_file(str(wav_path))[3][0])
            lang_code = lang_pred.split(':')[0].strip().lower()
            if lang_code in {'bn', 'bengali'}:
                dropped_bn += 1
                wav_path.unlink(missing_ok=True)
                mp4_path.unlink(missing_ok=True)
                continue
        except Exception:
            lang_pred = 'unknown'
            
        # 3. Extract 1-FPS clean face frames
        cmd_img = ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(mp4_path), '-vf', 'fps=1', '-frames:v', str(frames_per_clip), f"{stem}_%02d.jpg"]
        subprocess.run(cmd_img, check=True)
        mp4_path.unlink(missing_ok=True)
        
        # Collect extracted frames
        frame_files = sorted(stem.parent.glob(f"{stem.name}_*.jpg"))
        for k, jpg in enumerate(frame_files):
            pair_id = f"vox2test:{ident}:{video}:{Path(m).stem}:{k}"
            extracted_pairs.append({
                'pair_id': pair_id,
                'identity': f"vox2test_{ident}",
                'spk_id': f"vox2test_{ident}",
                'video': video,
                'voice_path': str(wav_path),
                'face_path': str(jpg),
                'lang': lang_pred
            })
            
        if idx % 500 == 0 and idx > 0:
            print(f'   Processed {idx}/{len(mp4_members)} mp4s -> {len(extracted_pairs)} samples (dropped {dropped_bn} Bengali)')

# Remove large archive
Path(zpath).unlink(missing_ok=True)
meta_df = pd.DataFrame(extracted_pairs)
print(f'\\n[+] Total clean pairs extracted: {len(meta_df)} across {meta_df["identity"].nunique()} unique identities!')
print(f'[+] Dropped Bengali audio clips: {dropped_bn}')
""")

    # Cell 4: Initialize Best Embedding Models
    add_code("""print('=' * 80)
print(' INITIALIZING BEST FOUNDATION ENCODERS')
print('=' * 80)

# 1. FaceNet (512-D)
print('[*] Loading FaceNet (InceptionResnetV1 VGGFace2)...')
facenet_model = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# 2. ArcFace Deep ResNet-100 (512-D)
print('[*] Downloading ArcFace Glint360k ONNX model...')
onnx_path = 'glintr100.onnx'
if not os.path.exists(onnx_path):
    urllib.request.urlretrieve('https://huggingface.co/HammadNaseer/arcface-glintr100-onnx/resolve/main/glintr100.onnx', onnx_path)
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
arcface_session = ort.InferenceSession(onnx_path, providers=providers)

# 3. SpeechBrain ECAPA-TDNN (192-D)
print('[*] Loading SpeechBrain ECAPA-TDNN...')
ecapa_model = ECAPAClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': str(DEVICE)})

# 4. Microsoft WavLM Base+ (512-D)
print('[*] Loading Microsoft WavLM Base+...')
wavlm_extractor = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
wavlm_model = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval().to(DEVICE)

print('[OK] All 4 best foundation encoders loaded and ready on GPU!')
""")

    # Cell 5: Extract Clean Face Embeddings (Batched)
    add_code("""print('=' * 80)
print(' EXTRACTING CLEAN FACE EMBEDDINGS (FACENET & ARCFACE-R100)')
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
    imgs_fn = []
    imgs_arc = []
    
    for p in batch_paths:
        try:
            im = Image.open(p).convert('RGB')
            imgs_fn.append(img_transform_facenet(im))
            imgs_arc.append(img_transform_arcface(im))
        except Exception:
            imgs_fn.append(torch.zeros(3, 160, 160))
            imgs_arc.append(torch.zeros(3, 112, 112))
            
    # FaceNet forward
    with torch.no_grad():
        t_fn = torch.stack(imgs_fn).to(DEVICE)
        out_fn = facenet_model(t_fn).cpu().numpy()
        facenet_embs.append(out_fn)
        
    # ArcFace forward
    t_arc = torch.stack(imgs_arc).numpy().astype(np.float32)
    ort_inputs = {arcface_session.get_inputs()[0].name: t_arc}
    out_arc = arcface_session.run(None, ort_inputs)[0]
    arcface_embs.append(out_arc)
    
    if i % 1000 == 0 and i > 0:
        print(f'   Extracted {i}/{len(face_paths)} faces...')

facenet_mat = np.vstack(facenet_embs).astype(np.float32)
arcface_mat = np.vstack(arcface_embs).astype(np.float32)

print(f'[+] FaceNet Shape: {facenet_mat.shape}')
print(f'[+] ArcFace-R100 Shape: {arcface_mat.shape}')
""")

    # Cell 6: Extract Clean Voice Embeddings (ECAPA & WavLM)
    add_code("""print('=' * 80)
print(' EXTRACTING CLEAN VOICE EMBEDDINGS (ECAPA-TDNN & WAVLM BASE+)')
print('=' * 80)

# Unique audio files caching
unique_wavs = meta_df['voice_path'].unique()
print(f'Total unique audio clips to encode: {len(unique_wavs)}')

wav_to_ecapa = {}
wav_to_wavlm = {}

for idx, wp in enumerate(unique_wavs):
    try:
        sig, sr = torchaudio.load(wp)
        if sr != 16000:
            sig = torchaudio.functional.resample(sig, sr, 16000)
            
        # 1. ECAPA
        with torch.no_grad():
            emb_ecapa = ecapa_model.encode_batch(sig.to(DEVICE)).squeeze().cpu().numpy()
            wav_to_ecapa[wp] = emb_ecapa
            
        # 2. WavLM
        inputs = wavlm_extractor(sig.squeeze().numpy(), sampling_rate=16000, return_tensors='pt', padding=True)
        with torch.no_grad():
            emb_wavlm = wavlm_model(inputs.input_values.to(DEVICE)).embeddings.squeeze().cpu().numpy()
            wav_to_wavlm[wp] = emb_wavlm
            
    except Exception as e:
        wav_to_ecapa[wp] = np.zeros(192, dtype=np.float32)
        wav_to_wavlm[wp] = np.zeros(512, dtype=np.float32)
        
    if idx % 500 == 0 and idx > 0:
        print(f'   Encoded {idx}/{len(unique_wavs)} voice files...')

# Map back to rows
ecapa_mat = np.array([wav_to_ecapa[p] for p in meta_df['voice_path'].values], dtype=np.float32)
wavlm_mat = np.array([wav_to_wavlm[p] for p in meta_df['voice_path'].values], dtype=np.float32)

print(f'[+] ECAPA Shape: {ecapa_mat.shape}')
print(f'[+] WavLM Shape: {wavlm_mat.shape}')
""")

    # Cell 7: Save Embeddings to Parquet & Clean Up /tmp
    add_code("""print('=' * 80)
print(' EXPORTING FINAL CLEAN EMBEDDINGS & METADATA TO PARQUET')
print('=' * 80)

out_dir = Path('vox2_test_features')
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Save metadata index
meta_df[['pair_id', 'identity', 'spk_id', 'video', 'lang']].to_parquet(out_dir / 'ext_vox2test_metadata.parquet', index=False)

# 2. Save face embeddings
pd.DataFrame(facenet_mat).to_parquet(out_dir / 'ext_vox2test_facenet_512d.parquet', index=False)
pd.DataFrame(arcface_mat).to_parquet(out_dir / 'ext_vox2test_arcface_r100_512d.parquet', index=False)

# 3. Save voice embeddings
pd.DataFrame(ecapa_mat).to_parquet(out_dir / 'ext_vox2test_ecapa_192d.parquet', index=False)
pd.DataFrame(wavlm_mat).to_parquet(out_dir / 'ext_vox2test_wavlm_512d.parquet', index=False)

print('[*] Directory contents:')
for f in out_dir.glob('*.parquet'):
    print(f'   - {f.name}: {f.stat().st_size / (1024**2):.2f} MB')

# 4. Clean up raw media in /tmp
shutil.rmtree(WORK, ignore_errors=True)
if os.path.exists('glintr100.onnx'):
    os.remove('glintr100.onnx')

print('\\n[DONE] VoxCeleb2 Test Extraction Complete!')
""")

    out_file = Path("nym_ext1_vox2_test/nym_ext1_vox2_test.ipynb")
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
    create_ext1_notebook()
