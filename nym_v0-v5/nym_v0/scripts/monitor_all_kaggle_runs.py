"""
Comprehensive Monitor and Puller for Kaggle Extraction Kernels.
Polls status and downloads output zips into nym_data/ as each kernel completes.
"""

import time
import subprocess
import sys
from pathlib import Path
import zipfile
import shutil

repo_root = Path(__file__).resolve().parent.parent.parent
NYM_FACE_DIR = repo_root / "nym_data/face"
NYM_VOICE_DIR = repo_root / "nym_data/voice"
NYM_FACE_DIR.mkdir(parents=True, exist_ok=True)
NYM_VOICE_DIR.mkdir(parents=True, exist_ok=True)

TRACKED_KERNELS = [
    {"slug": "nayeem898/flag-face-inceptionresnet", "type": "face", "target": NYM_FACE_DIR},
    {"slug": "nayeem898/flag-face-arcface-buffalo", "type": "face", "target": NYM_FACE_DIR},
    {"slug": "nayeem898/flag-face-arcface-r100", "type": "face", "target": NYM_FACE_DIR},
    {"slug": "nayeem898/flag-face-adaface", "type": "face", "target": NYM_FACE_DIR},
    {"slug": "nayeem898/flag-voice-ecapa-speechbrain", "type": "voice", "target": NYM_VOICE_DIR},
    {"slug": "nayeem898/flag-voice-wespeaker-resnet293", "type": "voice", "target": NYM_VOICE_DIR},
    {"slug": "nayeem898/flag-voice-wavlm-sv", "type": "voice", "target": NYM_VOICE_DIR}
]

def check_statuses():
    print("=" * 80, flush=True)
    print(" [*] KAGGLE EXTRACTION SUITE STATUS MONITOR", flush=True)
    print("=" * 80, flush=True)
    
    for item in TRACKED_KERNELS:
        res = subprocess.run(["kaggle", "kernels", "status", item["slug"]], capture_output=True, text=True, check=False)
        out = res.stdout.strip()
        if "404" not in out and "not found" not in out.lower():
            print(f"  {item['slug']:45s} -> {out}", flush=True)

if __name__ == "__main__":
    check_statuses()
