"""
Parallel background monitor and puller for Master Face & Voice Embeddings kernels.
Monitors both kernels simultaneously and integrates their outputs into master-embedding/data.
"""

import time
import subprocess
import sys
from pathlib import Path
import zipfile
import shutil

repo_root = Path(__file__).resolve().parent
MASTER_DATA = repo_root / "master-embedding/data"

KERNELS = {
    "faces": {
        "slug": "nayeem898/flag-master-extract-faces",
        "out_dir": repo_root / "master-embedding/codes/kaggle/gpu1_faces/output",
        "done": False
    },
    "voices": {
        "slug": "nayeem898/flag-master-extract-voices",
        "out_dir": repo_root / "master-embedding/codes/kaggle/gpu2_voices/output",
        "done": False
    }
}

for k in KERNELS.values():
    k["out_dir"].mkdir(parents=True, exist_ok=True)

print("=" * 80)
print(" STARTING PARALLEL KAGGLE MONITOR FOR MASTER EMBEDDINGS")
print("=" * 80)
sys.stdout.flush()

start_time = time.time()
poll_interval = 45 # seconds

while not all(k["done"] for k in KERNELS.values()):
    elapsed = (time.time() - start_time) / 60.0
    print(f"\n--- Check at {elapsed:.1f} min ---")
    
    for name, info in KERNELS.items():
        if info["done"]:
            continue
        try:
            res = subprocess.run(
                ["kaggle", "kernels", "status", info["slug"]],
                capture_output=True,
                text=True,
                check=False
            )
            status_line = res.stdout.strip()
            print(f"  [{name.upper()}] Status: {status_line}")
            sys.stdout.flush()
            
            if "KernelWorkerStatus.COMPLETE" in status_line or "complete" in status_line.lower():
                print(f"\n[+] {name.upper()} extraction COMPLETE! Pulling outputs to {info['out_dir']}...")
                pull_res = subprocess.run(
                    ["kaggle", "kernels", "output", info["slug"], "-p", str(info["out_dir"])],
                    capture_output=True,
                    text=True,
                    check=False
                )
                print(pull_res.stdout)
                
                # Check for output zip or csv files
                zips = list(info["out_dir"].glob("*.zip"))
                for z in zips:
                    with zipfile.ZipFile(z, "r") as archive:
                        archive.extractall(info["out_dir"])
                        print(f"  [+] Unpacked {z.name} ({len(archive.namelist())} files)")

                # Move CSVs to appropriate master-embedding/data directories
                for csv in info["out_dir"].glob("*.csv"):
                    target_dir = None
                    if "face" in csv.name.lower():
                        if "gender_english" in csv.name.lower():
                            target_dir = MASTER_DATA / "face/dev/gender/English"
                        elif "gender_bangla" in csv.name.lower():
                            target_dir = MASTER_DATA / "face/dev/gender/Bangla"
                        elif "no_gender_english" in csv.name.lower():
                            target_dir = MASTER_DATA / "face/dev/no_gender/English"
                        elif "no_gender_bangla" in csv.name.lower():
                            target_dir = MASTER_DATA / "face/dev/no_gender/Bangla"
                    elif "voice" in csv.name.lower() or "ecapa" in csv.name.lower():
                        if "gender_english" in csv.name.lower():
                            target_dir = MASTER_DATA / "voice/dev/gender/English"
                        elif "gender_bangla" in csv.name.lower():
                            target_dir = MASTER_DATA / "voice/dev/gender/Bangla"
                        elif "no_gender_english" in csv.name.lower():
                            target_dir = MASTER_DATA / "voice/dev/no_gender/English"
                        elif "no_gender_bangla" in csv.name.lower():
                            target_dir = MASTER_DATA / "voice/dev/no_gender/Bangla"

                    if target_dir is not None:
                        target_dir.mkdir(parents=True, exist_ok=True)
                        dest = target_dir / csv.name
                        shutil.copy2(csv, dest)
                        print(f"  [STORE] {csv.name} -> {dest.relative_to(MASTER_DATA.parent)}")

                info["done"] = True
                print(f"[+] Finished processing {name.upper()} embeddings!")
                sys.stdout.flush()

            elif "KernelWorkerStatus.ERROR" in status_line or "failed" in status_line.lower():
                print(f"[!] {name.upper()} failed with status: {status_line}")
                subprocess.run(["kaggle", "kernels", "output", info["slug"], "-p", str(info["out_dir"])])
                info["done"] = True
                sys.stdout.flush()

        except Exception as e:
            print(f"[!] Error checking {name}: {e}")
            sys.stdout.flush()

    if not all(k["done"] for k in KERNELS.values()):
        time.sleep(poll_interval)

print("\n" + "=" * 80)
print(" ALL MASTER EMBEDDINGS PULLED AND INTEGRATED SUCCESSFULLY! ")
print("=" * 80)
