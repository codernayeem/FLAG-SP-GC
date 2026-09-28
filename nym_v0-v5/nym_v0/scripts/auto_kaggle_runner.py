"""
Continuous Autonomous Kaggle Extraction Runner.
Keeps Kaggle's 2 concurrent GPU slots 100% saturated.
Automatically pulls completed embeddings into nym_data/ and pushes the next queued model.
"""

import time
import subprocess
import sys
import json
import zipfile
import shutil
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent.parent
DEPLOY_SCRIPT = repo_root / "nym_v0/scripts/deploy_kaggle_kernels.py"
NYM_FACE_DIR = repo_root / "nym_data/face"
NYM_VOICE_DIR = repo_root / "nym_data/voice"
TEMP_DIR = repo_root / "nym_data/temp_pulls"
NYM_FACE_DIR.mkdir(parents=True, exist_ok=True)
NYM_VOICE_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Queue of the 8 specialist extraction kernels across the 2 GPU slots
QUEUE = [
    {"key": "1_face_inception_resnet", "slug": "nayeem898/flag-face-inceptionresnet", "type": "face", "target": NYM_FACE_DIR, "zip": "facenet_embeddings.zip"},
    {"key": "2_face_arcface_buffalo", "slug": "nayeem898/flag-face-arcface-buffalo", "type": "face", "target": NYM_FACE_DIR, "zip": "arcface_embeddings.zip"},
    {"key": "5_voice_ecapa_speechbrain", "slug": "nayeem898/flag-voice-ecapa-speechbrain", "type": "voice", "target": NYM_VOICE_DIR, "zip": "ecapa_embeddings.zip"},
    {"key": "6_voice_wespeaker_resnet293", "slug": "nayeem898/flag-voice-wespeaker-resnet293", "type": "voice", "target": NYM_VOICE_DIR, "zip": "wespeaker_embeddings.zip"},
    {"key": "3_face_arcface_r100", "slug": "nayeem898/flag-face-arcface-r100", "type": "face", "target": NYM_FACE_DIR, "zip": "arcface_r100_embeddings.zip"},
    {"key": "4_face_adaface", "slug": "nayeem898/flag-face-adaface", "type": "face", "target": NYM_FACE_DIR, "zip": "adaface_embeddings.zip"},
    {"key": "7_voice_wavlm_sv", "slug": "nayeem898/flag-voice-wavlm-sv", "type": "voice", "target": NYM_VOICE_DIR, "zip": "wavlm_embeddings.zip"}
]

# Track states: 'pending', 'running', 'queued', 'complete', 'failed'
states = {item["slug"]: "pending" for item in QUEUE}
# The first 2 kernels are active on Kaggle
states["nayeem898/flag-face-inceptionresnet"] = "running"
states["nayeem898/flag-face-arcface-buffalo"] = "running"

def get_status(slug):
    res = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True, check=False)
    out = res.stdout.strip().lower()
    if "complete" in out: return "complete"
    if "running" in out: return "running"
    if "queued" in out: return "queued"
    if "error" in out or "failed" in out: return "failed"
    return "unknown"

def pull_output(item):
    if not item["target"] or not item["zip"]:
        return
    print(f"\n[+] Pulling outputs for {item['slug']} into {item['target']}...", flush=True)
    temp_sub = TEMP_DIR / item["key"]
    temp_sub.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", item["slug"], "-p", str(temp_sub)], check=True)
    
    zip_path = temp_sub / item["zip"]
    if zip_path.exists():
        print(f"  [+] Unpacking {zip_path.name} ({zip_path.stat().st_size / (1024*1024):.2f} MB)...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(item["target"])
    else:
        for f in temp_sub.glob("*.parquet"):
            shutil.copy2(f, item["target"] / f.name)
    print(f"[+] Output integrated successfully!", flush=True)

def run_loop():
    print("=" * 80, flush=True)
    print(" [*] AUTONOMOUS KAGGLE EXTRACTION RUNNER STARTED", flush=True)
    print("=" * 80, flush=True)
    
    start_t = time.time()
    while True:
        elapsed = (time.time() - start_t) / 60.0
        active_count = 0
        
        # Check active items
        for item in QUEUE:
            slug = item["slug"]
            cur_state = states[slug]
            if cur_state in ["running", "queued"]:
                real_status = get_status(slug)
                if real_status == "complete":
                    print(f"[{elapsed:.1f} min] {slug} -> COMPLETE!", flush=True)
                    states[slug] = "complete"
                    pull_output(item)
                elif real_status == "failed":
                    print(f"[{elapsed:.1f} min] {slug} -> FAILED!", flush=True)
                    states[slug] = "failed"
                else:
                    active_count += 1
                    
        # If slots are open (< 2 active), push the next pending kernel in queue
        if active_count < 2:
            for item in QUEUE:
                slug = item["slug"]
                if states[slug] == "pending":
                    print(f"\n[*] GPU Slot Available ({active_count}/2 active). Deploying {item['key']}...", flush=True)
                    subprocess.run([sys.executable, str(DEPLOY_SCRIPT), item["key"]], check=False)
                    states[slug] = "running"
                    active_count += 1
                    time.sleep(10)
                    if active_count >= 2:
                        break
                        
        # Check if all completed
        if all(states[s] in ["complete", "failed"] for s in states):
            print("\n" + "=" * 80, flush=True)
            print(" [+] ALL QUEUED EXTRACTIONS HAVE COMPLETED!", flush=True)
            print("=" * 80, flush=True)
            break
            
        time.sleep(40)

if __name__ == "__main__":
    run_loop()
