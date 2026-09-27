"""
Background polling and output puller for FLAG V18 Language-Adversarial Kernel.
Monitors Kaggle execution and pulls submission_v18_language_adversarial.zip upon completion.
"""

import time
import subprocess
import sys
from pathlib import Path
import zipfile

KERNEL_SLUG = "nayeem898/flag-v18-language-adversarial"
OUT_DIR = Path("nayeem_v18_mms_bengali/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[*] Starting background monitor for Kaggle kernel: {KERNEL_SLUG}")
sys.stdout.flush()

start_time = time.time()
poll_interval = 45 # seconds

while True:
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "status", KERNEL_SLUG],
            capture_output=True,
            text=True,
            check=False
        )
        status_line = res.stdout.strip()
        elapsed_min = (time.time() - start_time) / 60.0
        print(f"[{elapsed_min:.1f}m] Kaggle status: {status_line}")
        sys.stdout.flush()

        if "KernelWorkerStatus.COMPLETE" in status_line or "complete" in status_line.lower():
            print("\n[+] Kernel run completed! Pulling kernel outputs...")
            sys.stdout.flush()
            pull_res = subprocess.run(
                ["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)],
                capture_output=True,
                text=True,
                check=False
            )
            print(pull_res.stdout)
            print(pull_res.stderr)
            sys.stdout.flush()

            # Check for submission zip
            zips = list(OUT_DIR.glob("*.zip"))
            print(f"[+] Downloaded {len(zips)} zip archive(s): {[z.name for z in zips]}")
            
            for z in zips:
                with zipfile.ZipFile(z, "r") as archive:
                    names = archive.namelist()
                    print(f"  Archive: {z.name} ({z.stat().st_size:,} bytes) contains {len(names)} files:")
                    for n in names[:10]:
                        print(f"    - {n}")
            
            print("\n==================================================")
            print("  V18 KAGGLE RUN COMPLETED & OUTPUT DOWNLOADED!   ")
            print("==================================================")
            sys.stdout.flush()
            break

        elif "KernelWorkerStatus.ERROR" in status_line or "error" in status_line.lower() or "failed" in status_line.lower():
            print(f"\n[!] Kernel terminated with error: {status_line}")
            sys.stdout.flush()
            # Still pull logs/output to diagnose
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)])
            break

    except Exception as e:
        print(f"[!] Polling exception: {e}")
        sys.stdout.flush()

    time.sleep(poll_interval)
