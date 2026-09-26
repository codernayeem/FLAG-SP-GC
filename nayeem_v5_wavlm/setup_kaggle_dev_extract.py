import json
from pathlib import Path


def create_dev_extraction_notebook(lang_name, dataset_slug, zip_name, manifest_name, out_csv):
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# FLAG 2027: Dev Set WavLM Feature Extraction ({lang_name.capitalize()})\n",
                    f"- Audio Encoder: `microsoft/wavlm-base-plus-sv` (512-D L2 Normalized)\n",
                    f"- Dataset: `nayeem898/{dataset_slug}`\n",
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
                    "# 1. Locate dataset and manifest\n",
                    f"manifest_candidates = list(Path('/kaggle/input').glob('**/{manifest_name}'))\n",
                    "if len(manifest_candidates) > 0:\n",
                    "    manifest_path = manifest_candidates[0]\n",
                    "    audio_root = manifest_path.parent\n",
                    "    print(f'Found manifest directly at: {manifest_path}')\n",
                    "else:\n",
                    f"    zip_candidates = list(Path('/kaggle/input').glob('**/{zip_name}'))\n",
                    "    assert len(zip_candidates) > 0, 'Cannot find dataset zip!'\n",
                    "    extract_dir = Path('/kaggle/temp_extract')\n",
                    "    extract_dir.mkdir(parents=True, exist_ok=True)\n",
                    "    print(f'Unzipping {zip_candidates[0]} to {extract_dir}...')\n",
                    "    with zipfile.ZipFile(zip_candidates[0], 'r') as zf:\n",
                    "        zf.extractall(extract_dir)\n",
                    f"    manifest_path = list(extract_dir.glob('**/{manifest_name}'))[0]\n",
                    "    audio_root = manifest_path.parent\n",
                    "\n",
                    "df_manifest = pd.read_csv(manifest_path)\n",
                    "print(f'Loaded manifest: {len(df_manifest)} clips')\n",
                    "print(df_manifest.head())\n"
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
                    "    vpath = audio_root / row.archive_path\n",
                    "    if not vpath.exists():\n",
                    "        cands = list(audio_root.glob(f'**/{row.filename}'))\n",
                    "        assert len(cands) > 0, f'File not found: {row.archive_path}'\n",
                    "        vpath = cands[0]\n",
                    "    \n",
                    "    wav, sr = sf.read(vpath)\n",
                    "    if len(wav.shape) > 1:\n",
                    "        wav = np.mean(wav, axis=1)\n",
                    "    wav = wav.astype(np.float32)\n",
                    "    \n",
                    "    max_len = 16000 * 20\n",
                    "    if len(wav) > max_len:\n",
                    "        wav = wav[:max_len]\n",
                    "    \n",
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
                    "feat_cols = [f'f{j}' for j in range(embeddings.shape[1])]\n",
                    "df_feats = pd.DataFrame(embeddings, columns=feat_cols)\n",
                    "df_out = pd.concat([df_manifest[['track_type', 'lang_folder', 'filename', 'archive_path']], df_feats], axis=1)\n",
                    "\n",
                    f"out_path = Path('/kaggle/working/{out_csv}')\n",
                    "df_out.to_csv(out_path, index=False)\n",
                    "print(f'Saved dev embeddings to {out_path} (Size: {out_path.stat().st_size / (1024*1024):.2f} MB)')\n",
                    "print('Sample output:')\n",
                    "print(df_out.iloc[:3, :6])\n"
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


def create_kernel_metadata(kernel_slug, title, notebook_name, dataset_slug):
    return {
        "id": f"nayeem898/{kernel_slug}",
        "title": title,
        "code_file": notebook_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [
            f"nayeem898/{dataset_slug}"
        ],
        "competition_sources": [],
        "kernel_sources": []
    }


def main():
    base_dir = Path("f:/FLAG-SP-GC/nayeem_v5_wavlm/kaggle_dev")
    base_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        {
            "lang": "english",
            "kernel_slug": "flag-wavlm-extract-dev-en",
            "title": "FLAG WavLM Extract Dev English",
            "dataset_slug": "flag-dev-voices-english",
            "zip_name": "flag_dev_voices_english.zip",
            "manifest_name": "manifest_dev_english.csv",
            "out_csv": "dev_english_voices_wavlm_512.csv",
        },
        {
            "lang": "bangla",
            "kernel_slug": "flag-wavlm-extract-dev-bn",
            "title": "FLAG WavLM Extract Dev Bangla",
            "dataset_slug": "flag-dev-voices-bangla",
            "zip_name": "flag_dev_voices_bangla.zip",
            "manifest_name": "manifest_dev_bangla.csv",
            "out_csv": "dev_bangla_voices_wavlm_512.csv",
        },
    ]

    for cfg in configs:
        kdir = base_dir / cfg["kernel_slug"]
        kdir.mkdir(parents=True, exist_ok=True)

        nb_name = f"{cfg['kernel_slug']}.ipynb"
        nb = create_dev_extraction_notebook(
            cfg["lang"],
            cfg["dataset_slug"],
            cfg["zip_name"],
            cfg["manifest_name"],
            cfg["out_csv"]
        )
        with open(kdir / nb_name, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)

        meta = create_kernel_metadata(cfg["kernel_slug"], cfg["title"], nb_name, cfg["dataset_slug"])
        with open(kdir / "kernel-metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"Generated kernel in: {kdir}")


if __name__ == "__main__":
    main()
