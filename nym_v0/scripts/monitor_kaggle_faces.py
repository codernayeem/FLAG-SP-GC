"""
Monitor and pull script for Kaggle Face Embeddings extraction kernel.
Monitors nayeem898/flag-master-extract-faces and unpacks into nym_data/face/.
"""

import time
import subprocess
import sys
from pathlib import Path
import zipfile
import shutil

repo_root = Path(__file__).resolve().parent.parent
NYM_FACE_DIR = repo_root / "nym_data/face"
NYM_FACE_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SLUG = "nayeem898/flag-master-extract-faces"
TEMP_OUT = repo_root / "nym_data/temp_faces_kaggle"
TEMP_OUT.mkdir(parents=True, exist_ok=True)

def monitor():
    print("=" * 80)
    print(f"[*] MONITORING KAGGLE KERNEL: {KERNEL_SLUG}")
    print("=" * 80)
    
    start_t = time.time()
    while True:
        res = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True, check=False)
        status = res.stdout.strip()
        elapsed = (time.time() - start_t) / 60.0
        print(f"[{elapsed:.1f} min] Kernel Status: {status}")
        
        if "KernelWorkerStatus.COMPLETE" in status or "complete" in status.lower():
            print("\n[+] Kernel run complete! Pulling output...")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(TEMP_OUT)], check=True)
            
            # Check for master_face_embeddings.zip or CSVs
            zip_cand = TEMP_OUT / "master_face_embeddings.zip"
            if zip_cand.exists():
                print(f"[+] Found {zip_cand.name} ({zip_cand.stat().st_size / (1024*1024):.2f} MB). Unpacking into {NYM_FACE_DIR}...")
                with zipfile.ZipFile(zip_cand, "r") as zf:
                    zf.extractall(NYM_FACE_DIR)
            else:
                for f in TEMP_OUT.glob("*.csv"):
                    shutil.copy2(f, NYM_FACE_DIR / f.name)
            
            print(f"[+] All Face Embeddings integrated into: {NYM_FACE_DIR}")
            break
            
        elif "failed" in status.lower() or "error" in status.lower():
            print(f"[!] Kernel failed with status: {status}")
            break
            
        time.sleep(30)

if __name__ == "__main__":
    monitor()
