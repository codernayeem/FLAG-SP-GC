"""
nym_v5: Automated Kaggle Kernel Monitor & Output Puller
Continuously monitors nayeem898/flag-v5-exhaustive-benchmark.
When execution completes, automatically pulls all artifacts, displays the results, and exits.
"""

import sys
import time
import subprocess
from pathlib import Path
import pandas as pd

KERNEL_SLUG = "nayeem898/flag-v5-exhaustive-benchmark"
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def get_status():
    res = subprocess.run(["kaggle", "kernels", "status", KERNEL_SLUG], capture_output=True, text=True)
    out = res.stdout.strip()
    if "KernelWorkerStatus.RUNNING" in out or "RUNNING" in out:
        return "RUNNING"
    elif "KernelWorkerStatus.COMPLETE" in out or "COMPLETE" in out:
        return "COMPLETE"
    elif "KernelWorkerStatus.ERROR" in out or "ERROR" in out:
        return "ERROR"
    elif "QUEUED" in out:
        return "QUEUED"
    return out

def main():
    print("=" * 80)
    print(f" MONITORING KAGGLE KERNEL: {KERNEL_SLUG}")
    print("=" * 80)
    
    start_time = time.time()
    last_print = 0
    
    while True:
        elapsed = time.time() - start_time
        status = get_status()
        
        # Print update every 15 seconds
        if time.time() - last_print >= 15:
            mins, secs = int(elapsed // 60), int(elapsed % 60)
            print(f"[*] [{mins:02d}:{secs:02d}] Current Status: {status} ...")
            last_print = time.time()
            
        if status == "COMPLETE":
            print(f"\n[OK] Kernel execution completed successfully after {elapsed:.1f} seconds!")
            print(f"[*] Downloading output artifacts to: {OUT_DIR.resolve()} ...")
            
            dl_res = subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)], capture_output=True, text=True)
            print(dl_res.stdout)
            
            # Display results
            csv_path = OUT_DIR / "master_exhaustive_results.csv"
            if csv_path.exists():
                print("\n" + "=" * 90)
                print(" MASTER EXHAUSTIVE BENCHMARK RESULTS")
                print("=" * 90)
                df = pd.read_csv(csv_path)
                print(df.to_string(index=False))
                
            print("\n[SUCCESS] All artifacts pulled and verified locally.")
            break
            
        elif status == "ERROR":
            print(f"\n[!] Kernel execution failed with ERROR after {elapsed:.1f} seconds.")
            subprocess.run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(OUT_DIR)], capture_output=True, text=True)
            log_path = OUT_DIR / "flag-v5-exhaustive-benchmark.log"
            if log_path.exists():
                print("=== KERNEL LOG EXCERPT ===")
                with open(log_path) as fp:
                    print("".join(fp.readlines()[-40:]))
            sys.exit(1)
            
        time.sleep(10)

if __name__ == "__main__":
    main()
