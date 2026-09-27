import subprocess
import time
import sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

def wait_face_extract():
    kernel_id = "nayeem898/flag-face-extract-gpu"
    user_name, kernel_slug = "nayeem898", "flag-face-extract-gpu"
    print(f"[*] Watching face extraction kernel: {kernel_id}")
    api = KaggleApi()
    api.authenticate()

    t0 = time.time()
    while True:
        res = subprocess.run(["kaggle", "kernels", "status", kernel_id], capture_output=True, text=True)
        status_str = res.stdout.strip()
        elapsed = time.time() - t0
        print(f"[{elapsed:5.1f}s] {status_str}")

        if "complete" in status_str.lower():
            print("\n[+] Face extraction completed successfully!")
            break
        elif "error" in status_str.lower():
            print("\n[-] Face extraction encountered error! Downloading log safely...")
            _safe_download(user_name, kernel_slug)
            sys.exit(1)

        time.sleep(15)

    _safe_download(user_name, kernel_slug)

def _safe_download(user_name, kernel_slug):
    out_dir = Path("nayeem_v6_refined/extract_face_embeddings_kaggle/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    g = KaggleApi.kernels_output.__globals__
    ReqClass = g.get("ApiListKernelSessionOutputRequest")
    import requests
    with api.build_kaggle_client() as client:
        req = ReqClass()
        req.user_name = user_name
        req.kernel_slug = kernel_slug
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
        
        for item in (resp.files or []):
            dest = out_dir / item.file_name
            r = requests.get(item.url)
            with open(dest, "wb") as fp:
                fp.write(r.content)
            print(f"[+] Downloaded {item.file_name} ({len(r.content)} bytes)")
        
        log_text = resp.log or ""
        log_file = out_dir / f"{kernel_slug}.log"
        with open(log_file, "w", encoding="utf-8") as fp:
            fp.write(log_text)
        print(f"[+] Saved log ({len(log_text)} chars)")

if __name__ == "__main__":
    wait_face_extract()
