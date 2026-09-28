import subprocess
import time
from pathlib import Path

KERNEL_SLUG = "nayeem898/flag-ext1-voxceleb2-test-clean-extraction"
OUTPUT_DIR = Path("nym_ext1_vox2_test/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[*] Starting autonomous monitor for Kaggle kernel: {KERNEL_SLUG}")
t0 = time.time()

while True:
    res = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True)
    status_line = res.stdout.strip()
    elapsed = time.time() - t0
    timestamp = time.strftime('%H:%M:%S')
    print(f"[{timestamp}] Status: {status_line}")

    if "COMPLETE" in status_line:
        print("[+] Kernel execution completed successfully!")
        break
    elif "ERROR" in status_line or "FAILED" in status_line:
        print(f"[-] Kernel execution failed: {status_line}")
        break

    time.sleep(20)

print(f"[*] Pulling outputs to {OUTPUT_DIR}...")
pull_res = subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUTPUT_DIR)], capture_output=True, text=True)
print(pull_res.stdout)

files = list(OUTPUT_DIR.glob("*"))
print(f"[+] Downloaded {len(files)} files:")
for f in files:
    print(f"   - {f.name} ({f.stat().st_size / 1024:.1f} KB)")

print(f"[OK] Autonomous monitor finished in {time.time() - t0:.1f}s.")
