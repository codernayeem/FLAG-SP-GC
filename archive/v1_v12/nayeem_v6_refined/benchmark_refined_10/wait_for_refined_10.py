import subprocess
import time
import sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi


def wait_and_download_refined_10():
    kernel_id = "nayeem898/flag-benchmark-refined-10"
    user_name, kernel_slug = "nayeem898", "flag-benchmark-refined-10"
    print(f"[*] Starting automated watcher for Refined 10 benchmark: {kernel_id}")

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

    out_dir = Path("nayeem_v6_refined/benchmark_refined_10")
    results_csv = out_dir / "benchmark_refined_10_results.csv"
    if results_csv.exists():
        print(f"\n[+] Successfully obtained {results_csv}!")
        print("\n" + "=" * 80)
        print(" FINAL REFINED 10 ARCHITECTURE BENCHMARK RESULTS")
        print("=" * 80)
        import pandas as pd
        df = pd.read_csv(results_csv)
        print(df.to_string(index=False))
        print("=" * 80)
    else:
        print(f"[-] Output file not found at {results_csv}")


def _safe_fetch(user_name, kernel_slug):
    out_dir = Path("nayeem_v6_refined/benchmark_refined_10")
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
    wait_and_download_refined_10()
