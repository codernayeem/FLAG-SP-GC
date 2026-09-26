import subprocess
import time
import sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

def wait_v7_combinations():
    kernel_id = "nayeem898/flag-benchmark-v7-combinations"
    user_name, kernel_slug = "nayeem898", "flag-benchmark-v7-combinations"
    print(f"[*] Starting automated watcher for V7 Combinations Benchmark: {kernel_id}")

    t0 = time.time()
    while True:
        try:
            res = subprocess.run(
                ["kaggle", "kernels", "status", kernel_id],
                capture_output=True,
                text=True,
                check=False
            )
            out = res.stdout.strip()
            elapsed = time.time() - t0
            print(f"[{elapsed:5.1f}s] {out}")

            if "COMPLETE" in out:
                print("\n[+] Kernel run completed successfully!")
                break
            elif "ERROR" in out:
                print("\n[-] Kernel encountered an error! Downloading log safely...")
                _safe_fetch(user_name, kernel_slug)
                sys.exit(1)
        except Exception as e:
            print(f"[!] Warning checking status: {e}")

        time.sleep(15)

    _safe_fetch(user_name, kernel_slug)

    out_dir = Path("nayeem_v7_combinations")
    results_csv = out_dir / "v7_combinations_results.csv"
    if results_csv.exists():
        print(f"\n[+] Successfully obtained {results_csv}!")
        print("\n" + "=" * 80)
        print(" FINAL V7 MODALITY COMBINATIONS BENCHMARK RESULTS")
        print("=" * 80)
        import pandas as pd
        df = pd.read_csv(results_csv)
        print(df.to_string(index=False))
        print("=" * 80)
    else:
        print(f"[-] Output file not found at {results_csv}")


def _safe_fetch(user_name, kernel_slug):
    out_dir = Path("nayeem_v7_combinations")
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
        
        # Download data files
        for item in (resp.files or []):
            dest = out_dir / item.file_name
            r = requests.get(item.url)
            with open(dest, "wb") as fp:
                fp.write(r.content)
            print(f"[+] Downloaded {item.file_name} ({len(r.content)} bytes)")
        
        # Save log safely
        log_text = resp.log or ""
        log_file = out_dir / f"{kernel_slug}.log"
        with open(log_file, "w", encoding="utf-8") as fp:
            fp.write(log_text)
        print(f"[+] Saved log safely ({len(log_text)} chars)")


if __name__ == "__main__":
    wait_v7_combinations()
