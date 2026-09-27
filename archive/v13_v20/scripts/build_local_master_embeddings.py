"""
Build local master embedding dataset structure and copy/index all existing features.
"""

import os
import shutil
from pathlib import Path
import pandas as pd

repo_root = Path(__file__).resolve().parent

MASTER_DIR = repo_root / "master-embedding"
DATA_DIR = MASTER_DIR / "data"
CODES_DIR = MASTER_DIR / "codes"

# Create folder structure
folders = [
    # Face directories
    DATA_DIR / "face/train/vggface_fc7_4096d",
    DATA_DIR / "face/train/inception_resnet_vggface2_512d",
    DATA_DIR / "face/dev/gender/English",
    DATA_DIR / "face/dev/gender/Bangla",
    DATA_DIR / "face/dev/no_gender/English",
    DATA_DIR / "face/dev/no_gender/Bangla",
    DATA_DIR / "face/external/mavceleb",

    # Voice directories
    DATA_DIR / "voice/train/ecapa_tdnn_192d",
    DATA_DIR / "voice/train/wavlm_512d",
    DATA_DIR / "voice/dev/gender/English",
    DATA_DIR / "voice/dev/gender/Bangla",
    DATA_DIR / "voice/dev/no_gender/English",
    DATA_DIR / "voice/dev/no_gender/Bangla",
    DATA_DIR / "voice/external/mavceleb",

    # Code directories
    CODES_DIR / "face",
    CODES_DIR / "voice",
    CODES_DIR / "kaggle",
    CODES_DIR / "utils",
]

for f in folders:
    f.mkdir(parents=True, exist_ok=True)
print("[+] Created master directory hierarchy.")

# Migration map: (source, destination)
copy_manifest = [
    # Train Face
    ("dataset/train_set/features/faces/train_English_faces.csv", DATA_DIR / "face/train/vggface_fc7_4096d/train_English_faces.csv"),
    ("nayeem/embeddings/train_English_faces_vggface2_512.csv", DATA_DIR / "face/train/inception_resnet_vggface2_512d/train_English_faces_vggface2_512.csv"),

    # Dev Face VGGFace fc7 (4096-D)
    ("dataset/dev_set/gender/features/English_test_faces.csv", DATA_DIR / "face/dev/gender/English/vggface_fc7_4096d.csv"),
    ("dataset/dev_set/gender/features/Bangla_test_faces.csv", DATA_DIR / "face/dev/gender/Bangla/vggface_fc7_4096d.csv"),
    ("dataset/dev_set/no_gender/features/English_test_faces.csv", DATA_DIR / "face/dev/no_gender/English/vggface_fc7_4096d.csv"),
    ("dataset/dev_set/no_gender/features/Bangla_test_faces.csv", DATA_DIR / "face/dev/no_gender/Bangla/vggface_fc7_4096d.csv"),

    # Dev Face InceptionResNet-V1 (512-D)
    ("nayeem/embeddings/gender_English_test_faces_vggface2_512.csv", DATA_DIR / "face/dev/gender/English/inception_resnet_vggface2_512d.csv"),
    ("nayeem/embeddings/gender_Bangla_test_faces_vggface2_512.csv", DATA_DIR / "face/dev/gender/Bangla/inception_resnet_vggface2_512d.csv"),

    # Dev Face Demographics
    ("nayeem_v15_age_polarisation/output/dev_faces_age_gender.csv", DATA_DIR / "face/dev/demographics_age_gender.csv"),

    # Train Voice ECAPA (192-D) & WavLM (512-D)
    ("dataset/train_set/features/voices/train_English_voices.csv", DATA_DIR / "voice/train/ecapa_tdnn_192d/train_English_voices.csv"),
    ("nayeem/embeddings/train_English_voices_wavlm_512.csv", DATA_DIR / "voice/train/wavlm_512d/train_English_voices_wavlm_512.csv"),

    # Dev Voice ECAPA (192-D)
    ("dataset/dev_set/gender/features/English_test_voices.csv", DATA_DIR / "voice/dev/gender/English/ecapa_tdnn_192d.csv"),
    ("dataset/dev_set/gender/features/Bangla_test_voices.csv", DATA_DIR / "voice/dev/gender/Bangla/ecapa_tdnn_192d.csv"),
    ("dataset/dev_set/no_gender/features/English_test_voices.csv", DATA_DIR / "voice/dev/no_gender/English/ecapa_tdnn_192d.csv"),
    ("dataset/dev_set/no_gender/features/Bangla_test_voices.csv", DATA_DIR / "voice/dev/no_gender/Bangla/ecapa_tdnn_192d.csv"),

    # Dev Voice WavLM (512-D)
    ("nayeem/embeddings/dev_english_voices_wavlm_512.csv", DATA_DIR / "voice/dev/wavlm_512d_english_all.csv"),
    ("nayeem/embeddings/dev_bangla_voices_wavlm_512.csv", DATA_DIR / "voice/dev/wavlm_512d_bangla_all.csv"),

    # Dev Voice Demographics
    ("nayeem_v15_age_polarisation/output/dev_voices_age_gender.csv", DATA_DIR / "voice/dev/demographics_age_gender.csv"),
]

copied_count = 0
total_bytes = 0

for src_rel, dst_path in copy_manifest:
    src_path = repo_root / src_rel
    if src_path.exists():
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dst_path)
            print(f" [COPY] {src_rel} -> {dst_path.relative_to(MASTER_DIR)} ({src_path.stat().st_size:,} bytes)")
        else:
            print(f" [EXISTS] {dst_path.relative_to(MASTER_DIR)} ({dst_path.stat().st_size:,} bytes)")
        copied_count += 1
        total_bytes += dst_path.stat().st_size
    else:
        print(f" [MISSING] {src_rel} (not found)")

print(f"\n[+] Master Dataset Index Complete! Organized {copied_count} files ({total_bytes / (1024*1024):.2f} MB)")
