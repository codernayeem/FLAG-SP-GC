import time
import subprocess
from pathlib import Path

def wait_for_kernel(kernel_id="nayeem898/flag-v9-calibrated-ensemble", poll_interval=20, timeout=1200):
    print(f"[*] Monitoring Kaggle kernel: {kernel_id}")
    start_time = time.time()
    
    while True:
        elapsed = int(time.time() - start_time)
        res = subprocess.run(["kaggle", "kernels", "status", kernel_id], capture_output=True, text=True)
        status_line = res.stdout.strip()
        print(f"[{elapsed:4d}s] {status_line}")
        
        if "COMPLETE" in status_line:
            print("[+] Kernel execution completed successfully!")
            return True
        elif "ERROR" in status_line or "FAILED" in status_line:
            print("[!] Kernel failed!")
            return False
            
        if elapsed > timeout:
            print("[!] Timeout reached!")
            return False
            
        time.sleep(poll_interval)

if __name__ == "__main__":
    wait_for_kernel()
