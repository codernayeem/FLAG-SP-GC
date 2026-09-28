"""
Automated Kaggle Kernel Packager & Deployer.
Packages any of the 9 modular notebooks with kernel-metadata.json and pushes to Kaggle.
"""

import os
import sys
import json
import shutil
import subprocess
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent.parent
NOTEBOOKS_DIR = repo_root / "nym_v0/notebooks"
DEPLOY_DIR = repo_root / "nym_v0/scripts/kaggle_staging"
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SPECS = {
    "0_gpu_smoke_test": {
        "nb": "0_gpu_smoke_test.ipynb",
        "slug": "flag-smoke-test-gpu",
        "title": "FLAG Smoke Test GPU"
    },
    "1_face_inception_resnet": {
        "nb": "1_face_inception_resnet.ipynb",
        "slug": "flag-face-inceptionresnet",
        "title": "FLAG Face InceptionResNet"
    },

    "2_face_arcface_buffalo": {
        "nb": "2_face_arcface_buffalo.ipynb",
        "slug": "flag-face-arcface-buffalo",
        "title": "FLAG Face ArcFace Buffalo"
    },
    "3_face_arcface_r100": {
        "nb": "3_face_arcface_r100.ipynb",
        "slug": "flag-face-arcface-r100",
        "title": "FLAG Face ArcFace R100"
    },
    "4_face_adaface": {
        "nb": "4_face_adaface.ipynb",
        "slug": "flag-face-adaface",
        "title": "FLAG Face AdaFace"
    },
    "5_voice_ecapa_speechbrain": {
        "nb": "5_voice_ecapa_speechbrain.ipynb",
        "slug": "flag-voice-ecapa-speechbrain",
        "title": "FLAG Voice ECAPA SpeechBrain"
    },
    "6_voice_wespeaker_resnet293": {
        "nb": "6_voice_wespeaker_resnet293.ipynb",
        "slug": "flag-voice-wespeaker-resnet293",
        "title": "FLAG Voice WeSpeaker ResNet293"
    },
    "7_voice_wavlm_sv": {
        "nb": "7_voice_wavlm_sv.ipynb",
        "slug": "flag-voice-wavlm-sv",
        "title": "FLAG Voice WavLM SV"
    }
}

def stage_kernel(key, enable_gpu="true"):
    spec = KERNEL_SPECS[key]
    stage_path = DEPLOY_DIR / key
    stage_path.mkdir(parents=True, exist_ok=True)
    
    # Copy notebook
    src_nb = NOTEBOOKS_DIR / spec["nb"]
    dst_nb = stage_path / spec["nb"]
    shutil.copy2(src_nb, dst_nb)
    
    # Write metadata
    meta = {
        "id": f"nayeem898/{spec['slug']}",
        "title": spec["title"],
        "code_file": spec["nb"],
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": enable_gpu,
        "enable_internet": "true",
        "dataset_sources": []
    }
    with open(stage_path / "kernel-metadata.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
        
    return stage_path, f"nayeem898/{spec['slug']}"

def push_kernel(key, enable_gpu="true"):
    stage_path, slug = stage_kernel(key, enable_gpu=enable_gpu)
    print(f"[*] Pushing {key} ({slug}) to Kaggle (GPU batch={enable_gpu})...")
    res = subprocess.run(["kaggle", "kernels", "push", "-p", str(stage_path)], capture_output=True, text=True, check=False)
    if "Maximum batch GPU session count" in res.stderr or "Maximum batch GPU session count" in res.stdout:
        print("[!] Batch GPU limit reached. Retrying push with enable_gpu=false for manual UI execution...")
        stage_path, slug = stage_kernel(key, enable_gpu="false")
        res = subprocess.run(["kaggle", "kernels", "push", "-p", str(stage_path)], capture_output=True, text=True, check=False)
    print(res.stdout.strip())
    if res.stderr.strip():
        print("[!] Stderr:", res.stderr.strip())
    return slug

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if target == "all_stage":
            for k in KERNEL_SPECS:
                stage_kernel(k)
            print("[+] All kernels staged in scripts/kaggle_staging/")
        elif target in KERNEL_SPECS:
            push_kernel(target)
        else:
            print(f"[!] Unknown target: {target}. Available: {list(KERNEL_SPECS.keys())}")
    else:
        print("Usage: python deploy_kaggle_kernels.py <kernel_key|all_stage>")
