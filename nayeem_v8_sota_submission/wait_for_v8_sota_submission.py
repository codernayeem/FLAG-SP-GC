import time
import subprocess
import sys
from pathlib import Path
import zipfile

KERNEL_SLUG = "nayeem898/flag-v8-sota-submission"
TARGET_DIR = Path("nayeem_v8_sota_submission")

def check_status():
    res = subprocess.run(
        ["kaggle", "kernels", "status", KERNEL_SLUG],
        capture_output=True,
        text=True
    )
    out = res.stdout.strip()
    return out

def main():
    print(f"[*] Monitoring Kaggle kernel: {KERNEL_SLUG}")
    start_time = time.time()
    last_status = ""

    while True:
        status_line = check_status()
        if status_line != last_status:
            print(f"[{time.strftime('%H:%M:%S')}] {status_line}")
            last_status = status_line

        if "complete" in status_line.lower():
            print("\n[+] Kernel execution completed successfully!")
            break
        elif "failed" in status_line.lower() or "error" in status_line.lower():
            print(f"\n[-] Kernel failed! Status: {status_line}")
            sys.exit(1)

        time.sleep(20)

    elapsed = time.time() - start_time
    print(f"[+] Total elapsed time: {elapsed/60:.2f} minutes")

    print("[*] Downloading kernel output via Kaggle API...")
    import os
    os.environ["PYTHONUTF8"] = "1"
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    api.kernels_output(KERNEL_SLUG, path=str(TARGET_DIR))
    print("[+] Download complete.")

    # Verify submission zip
    sub_zip = TARGET_DIR / "submission_v6_sota.zip"
    if sub_zip.exists():
        print(f"[+] Found {sub_zip} ({sub_zip.stat().st_size} bytes)")
        with zipfile.ZipFile(sub_zip) as zf:
            for info in zf.infolist():
                lines = zf.read(info.filename).decode('utf-8').strip().split('\n')
                print(f"  {info.filename:45s} -> {len(lines):5d} lines, {info.file_size:6d} bytes")
    else:
        print(f"[-] Missing {sub_zip}")

if __name__ == "__main__":
    main()
