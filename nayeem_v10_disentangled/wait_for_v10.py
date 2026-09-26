import time
import subprocess
import os
import sys

def wait_for_kernel(kernel_id="nayeem898/flag-v10-disentangled-ensemble", poll_interval=25, timeout=1800):
    print(f"[*] Monitoring Kaggle kernel: {kernel_id}")
    start_time = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    
    while True:
        elapsed = int(time.time() - start_time)
        res = subprocess.run(["kaggle", "kernels", "status", kernel_id], capture_output=True, text=True, env=env)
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
    success = wait_for_kernel()
    sys.exit(0 if success else 1)
