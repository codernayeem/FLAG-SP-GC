import glob, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import evaluate_raw_proxy_v3

zips = sorted(glob.glob("nym_*/output/*.zip") + glob.glob("nym_v15*/*.zip"))
print(f"Found {len(zips)} submissions:")
results = []
for z in zips:
    try:
        mean_eer, cell_dict, _ = evaluate_raw_proxy_v3(z)
        results.append((mean_eer, z, cell_dict))
    except Exception as e:
        print(f"Error evaluating {z}: {e}")

results.sort(key=lambda x: x[0])
print("\n" + "="*95)
print(f"{'Overall EER':<12} | {'EN No-Gen':<10} | {'BN No-Gen':<10} | {'EN Gen':<10} | {'BN Gen':<10} | Submission File")
print("="*95)
for eer, path, c in results:
    en_ng = c[("no_gender", "English")]
    bn_ng = c[("no_gender", "Bangla")]
    en_g  = c[("gender", "English")]
    bn_g  = c[("gender", "Bangla")]
    print(f"{eer:6.2f}%     | {en_ng:6.2f}%   | {bn_ng:6.2f}%   | {en_g:6.2f}%   | {bn_g:6.2f}%   | {path}")
print("="*95)
