import time
import sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

def wait_face_smoke():
    kernel_id = "nayeem898/flag-face-smoke-test-gpu"
    print(f"[*] Watching face smoke test: {kernel_id}")
    api = KaggleApi()
    api.authenticate()
    user_name, kernel_slug = "nayeem898", "flag-face-smoke-test-gpu"

    import subprocess
    t0 = time.time()
    while True:
        res = subprocess.run(["kaggle", "kernels", "status", kernel_id], capture_output=True, text=True)
        status_str = res.stdout.strip()
        elapsed = time.time() - t0
        print(f"[{elapsed:5.1f}s] {status_str}")

        if "complete" in status_str.lower():
            print("\n[+] Face smoke test completed successfully!")
            break
        elif "error" in status_str.lower():
            print("\n[-] Face smoke test encountered error! Fetching log safely...")
            _fetch_log(api, user_name, kernel_slug)
            sys.exit(1)

        time.sleep(15)

    _fetch_log(api, user_name, kernel_slug)

def _fetch_log(api, user_name, kernel_slug):
    out_dir = Path("nayeem_v6_refined/smoke_test_face_kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)
    g = KaggleApi.kernels_output.__globals__
    ReqClass = g.get("ApiListKernelSessionOutputRequest")
    with api.build_kaggle_client() as client:
        req = ReqClass()
        req.user_name = user_name
        req.kernel_slug = kernel_slug
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
        log_text = resp.log or ""
        log_path = out_dir / f"{kernel_slug}.log"
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(log_text)
        print(f"[*] Saved log to {log_path} ({len(log_text)} chars)")
        for line in log_text.splitlines():
            if any(k in line for k in ["PASSED", "shape", "ms", "norms", "ERROR", "Traceback", "ImportError", "Device:"]):
                print(line.encode("ascii", "replace").decode("ascii"))

if __name__ == "__main__":
    wait_face_smoke()
