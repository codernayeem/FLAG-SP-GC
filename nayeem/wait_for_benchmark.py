import subprocess
import time
import sys
from pathlib import Path


def wait_and_download_benchmark():
    kernel_id = "nayeem898/flag-benchmark-15-gpu"
    print(f"[*] Starting automated watcher for Kaggle GPU benchmark: {kernel_id}")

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
                print("\n[-] Kernel encountered an error! Downloading log...")
                subprocess.run(
                    ["kaggle", "kernels", "output", kernel_id, "-p", "nayeem/kaggle_benchmark_gpu"],
                    check=False
                )
                sys.exit(1)
        except Exception as e:
            print(f"[!] Warning checking status: {e}")

        time.sleep(15)

    # Download output files
    out_dir = Path("nayeem")
    print(f"\n[*] Downloading benchmark outputs to {out_dir}...")
    subprocess.run(
        ["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)],
        check=True
    )

    results_csv = out_dir / "benchmark_15_results.csv"
    if results_csv.exists():
        print(f"\n[+] Successfully obtained {results_csv}!")
        print("\n" + "=" * 80)
        print(" FINAL 15-ARCHITECTURE BENCHMARK RESULTS")
        print("=" * 80)
        import pandas as pd
        df = pd.read_csv(results_csv)
        print(df.to_string(index=False))
        print("=" * 80)
    else:
        print(f"[-] Output file not found at {results_csv}")


if __name__ == "__main__":
    wait_and_download_benchmark()
