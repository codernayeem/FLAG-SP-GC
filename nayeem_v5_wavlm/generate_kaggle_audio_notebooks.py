import json
from pathlib import Path


def create_kaggle_extraction_notebook(part_num):
    manifest_name = f"manifest_part{part_num}.csv"
    zip_name = f"flag_train_voices_part{part_num}.zip"
    dataset_name = f"flag-train-voices-part{part_num}"
    out_csv = f"train_wavlm_embeddings_part{part_num}.csv"

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# FLAG 2027: WavLM Audio Feature Extraction (Part {part_num}/2)\n",
                    f"- Audio Encoder: `microsoft/wavlm-base-plus-sv` (512-D L2 Normalized)\n",
                    f"- Output: `/kaggle/working/{out_csv}`"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q soundfile transformers torchaudio"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, sys, time, zipfile\n",
                    "from pathlib import Path\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import soundfile as sf\n",
                    "import torch\n",
                    "import torch.nn.functional as F\n",
                    "from transformers import AutoFeatureExtractor, AutoModelForAudioXVector\n",
                    "\n",
                    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                    "print(f'Using device: {device}')\n",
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
                    f"# 1. Locate dataset and manifest\n",
                    f"manifest_candidates = list(Path('/kaggle/input').glob('**/{manifest_name}'))\n",
                    f"if len(manifest_candidates) > 0:\n",
                    f"    manifest_path = manifest_candidates[0]\n",
                    f"    audio_root = manifest_path.parent\n",
                    f"    print(f'Found dataset directly at: {{audio_root}}')\n",
                    f"else:\n",
                    f"    # Fallback if inside a zip\n",
                    f"    zip_candidates = list(Path('/kaggle/input').glob('**/{zip_name}'))\n",
                    f"    assert len(zip_candidates) > 0, 'Cannot find dataset files!'\n",
                    f"    extract_dir = Path('/kaggle/temp_extract')\n",
                    f"    extract_dir.mkdir(parents=True, exist_ok=True)\n",
                    f"    print(f'Unzipping {{zip_candidates[0]}} to {{extract_dir}}...')\n",
                    f"    with zipfile.ZipFile(zip_candidates[0], 'r') as zf:\n",
                    f"        zf.extractall(extract_dir)\n",
                    f"    manifest_path = list(extract_dir.glob('**/{manifest_name}'))[0]\n",
                    f"    audio_root = manifest_path.parent\n",
                    "\n",
                    f"df_manifest = pd.read_csv(manifest_path)\n",
                    f"print(f'Loaded manifest: {{len(df_manifest)}} rows')\n",
                    f"print(df_manifest.head())\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Load Microsoft WavLM model\n",
                    "model_id = 'microsoft/wavlm-base-plus-sv'\n",
                    "print(f'Loading {model_id} on {device}...')\n",
                    "feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)\n",
                    "model = AutoModelForAudioXVector.from_pretrained(model_id).to(device)\n",
                    "model.eval()\n",
                    "print('Model successfully loaded!')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Fast GPU Audio Extraction\n",
                    "embeddings = []\n",
                    "t0 = time.time()\n",
                    "n_total = len(df_manifest)\n",
                    "\n",
                    "for i, row in enumerate(df_manifest.itertuples(), 1):\n",
                    "    vpath = audio_root / row.voice_path\n",
                    "    if not vpath.exists():\n",
                    "        # Try searching by basename if directory structure changed\n",
                    "        cands = list(audio_root.glob(f'**/{Path(row.voice_path).name}'))\n",
                    "        if len(cands) > 0:\n",
                    "            vpath = cands[0]\n",
                    "    wav, sr = sf.read(vpath)\n",
                    "    if len(wav.shape) > 1:\n",
                    "        wav = np.mean(wav, axis=1)\n",
                    "    wav = wav.astype(np.float32)\n",
                    "    \n",
                    "    # Truncate very long audio or pad very short if needed\n",
                    "    max_len = 16000 * 20 # 20s max\n",
                    "    if len(wav) > max_len:\n",
                    "        wav = wav[:max_len]\n",
                    "        \n",
                    "    inputs = feature_extractor(wav, sampling_rate=16000, return_tensors='pt')\n",
                    "    input_values = inputs.input_values.to(device)\n",
                    "    \n",
                    "    with torch.no_grad():\n",
                    "        out = model(input_values)\n",
                    "        emb = F.normalize(out.embeddings, dim=-1)\n",
                    "        emb = emb.squeeze(0).cpu().numpy()\n",
                    "    embeddings.append(emb)\n",
                    "    \n",
                    "    if i % 250 == 0 or i == n_total:\n",
                    "        fps = i / (time.time() - t0)\n",
                    "        print(f'  + Processed [{i:4d}/{n_total:4d}] ({fps:.1f} clips/s)')\n",
                    "\n",
                    "embeddings = np.array(embeddings, dtype=np.float32)\n",
                    "print(f'Extraction complete! Total time: {time.time()-t0:.1f}s | Shape: {embeddings.shape}')\n"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"# 4. Save output CSV\n",
                    f"df_out = pd.DataFrame(embeddings)\n",
                    f"df_out['class_idx'] = df_manifest['class_idx'].values\n",
                    f"df_out['original_index'] = df_manifest['original_index'].values\n",
                    f"df_out['pair_id'] = df_manifest['pair_id'].values\n",
                    f"df_out['speaker_id'] = df_manifest['speaker_id'].values\n",
                    "\n",
                    f"out_path = Path('/kaggle/working/{out_csv}')\n",
                    f"df_out.to_csv(out_path, index=False)\n",
                    f"print(f'Saved embeddings to {{out_path}} (Size: {{out_path.stat().st_size / (1024*1024):.2f}} MB)')\n",
                    f"print('Sample output:')\n",
                    f"print(df_out.iloc[:3, :5])\n"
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


def create_kernel_meta(part_num):
    return {
        "id": f"nayeem898/flag-wavlm-extract-part-{part_num}",
        "title": f"FLAG WavLM Extract Part {part_num}",
        "code_file": f"kaggle_wavlm_extract_part{part_num}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [
            f"nayeem898/flag-train-voices-part{part_num}"
        ],
        "competition_sources": [],
        "kernel_sources": []
    }


if __name__ == "__main__":
    base_dir = Path("f:/FLAG-SP-GC/kaggle_kernels")
    base_dir.mkdir(parents=True, exist_ok=True)

    for p in [1, 2]:
        p_dir = base_dir / f"extract_part{p}"
        p_dir.mkdir(parents=True, exist_ok=True)

        nb = create_kaggle_extraction_notebook(p)
        nb_path = p_dir / f"kaggle_wavlm_extract_part{p}.ipynb"
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)

        meta = create_kernel_meta(p)
        meta_path = p_dir / "kernel-metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"Updated kernel files for Part {p}: {p_dir}")
