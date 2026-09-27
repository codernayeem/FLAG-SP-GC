"""
Parallel background monitor and puller for Master Face & Voice Embeddings kernels on Kaggle.
Monitors both kernels simultaneously and integrates their outputs into nym_data/face/ and nym_data/voice/.
"""

import time
import subprocess
import sys
from pathlib import Path
import zipfile
import shutil

repo_root = Path(__file__).resolve().parent.parent
NYM_FACE_DIR = repo_root / "nym_data/face"
NYM_VOICE_DIR = repo_root / "nym_data/voice"
NYM_FACE_DIR.mkdir(parents=True, exist_ok=True)
NYM_VOICE_DIR.mkdir(parents=True, exist_ok=True)

KERNELS = {
    "faces": {
        "slug": "nayeem898/flag-master-extract-faces",
        "target_dir": NYM_FACE_DIR,
        "zip_name": "master_face_embeddings.zip",
        "temp_dir": repo_root / "nym_data/temp_faces_kaggle",
        "done": False
    },
    "voices": {
        "slug": "nayeem898/flag-master-extract-voices",
        "target_dir": NYM_VOICE_DIR,
        "zip_name": "master_voice_embeddings.zip",
        "temp_dir": repo_root / "nym_data/temp_voices_kaggle",
        "done": False
    }
}

for k in KERNELS.values():
    k["temp_dir"].mkdir(parents=True, exist_ok=True)

def main():
    print("=" * 80, flush=True)
    print(" [*] STARTING PARALLEL KAGGLE EXTRACTION MONITOR", flush=True)
    print("=" * 80, flush=True)
    
    start_t = time.time()
    while not all(k["done"] for k in KERNELS.values()):
        elapsed = (time.time() - start_t) / 60.0
        print(f"\n--- Check at {elapsed:.1f} min ---", flush=True)
        
        for name, info in KERNELS.items():
            if info["done"]:
                continue
            res = subprocess.run(["kaggle", "kernels", "status", info["slug"]], capture_output=True, text=True, check=False)
            status = res.stdout.strip()
            print(f"  [{name.upper()}] Status: {status}", flush=True)
            
            if "KernelWorkerStatus.COMPLETE" in status or "complete" in status.lower():
                print(f"\n[+] {name.upper()} extraction COMPLETE! Pulling outputs to {info['temp_dir']}...", flush=True)
                subprocess.run(["kaggle", "kernels", "output", info["slug"], "-p", str(info["temp_dir"])], check=True)
                
                zip_cand = info["temp_dir"] / info["zip_name"]
                if zip_cand.exists():
                    print(f"  [+] Unpacking {zip_cand.name} into {info['target_dir']}...", flush=True)
                    with zipfile.ZipFile(zip_cand, "r") as zf:
                        zf.extractall(info["target_dir"])
                else:
                    for f in info["temp_dir"].glob("*.csv"):
                        shutil.copy2(f, info["target_dir"] / f.name)
                        
                print(f"  [+] Integration of {name.upper()} embeddings finished successfully!", flush=True)
                info["done"] = True
                
            elif "failed" in status.lower() or "error" in status.lower():
                print(f"  [!] {name.upper()} failed with status: {status}", flush=True)
                info["done"] = True
                
        time.sleep(40)


if __name__ == "__main__":
    main()
