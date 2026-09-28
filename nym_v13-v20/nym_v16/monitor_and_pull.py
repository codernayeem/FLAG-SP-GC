import os
import sys
import time
import subprocess
from pathlib import Path

KERNEL_ID = "nayeem898/flag-v16-coral-sinkhorn-diffusion"
OUTPUT_DIR = Path("nym_v16/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_cmd(cmd):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return res.stdout.strip(), res.stderr.strip(), res.returncode

def main():
    print(f"[*] Starting autonomous monitor for Kaggle kernel: {KERNEL_ID}")
    start_time = time.time()
    
    while True:
        stdout, stderr, code = run_cmd(f"kaggle kernels status {KERNEL_ID}")
        print(f"[{time.strftime('%H:%M:%S')}] Status: {stdout}")
        
        if "complete" in stdout.lower():
            print("[+] Kernel execution completed successfully!")
            break
        elif "error" in stdout.lower() or "failed" in stdout.lower():
            print(f"[!] Kernel failed with status: {stdout}")
            print(f"[!] Error output: {stderr}")
            break
            
        time.sleep(20)
        
    print(f"[*] Pulling outputs to {OUTPUT_DIR}...")
    stdout, stderr, code = run_cmd(f"kaggle kernels output {KERNEL_ID} -p {OUTPUT_DIR}")
    print(stdout)
    if stderr:
        print("[!] Stderr:", stderr)
        
    # Check outputs
    files = list(OUTPUT_DIR.glob("*"))
    print(f"[+] Downloaded {len(files)} files:")
    for f in files:
        print(f"   - {f.name} ({f.stat().st_size / 1024:.1f} KB)")
        
    print(f"[OK] Autonomous monitor finished in {time.time() - start_time:.1f}s.")

if __name__ == "__main__":
    main()
