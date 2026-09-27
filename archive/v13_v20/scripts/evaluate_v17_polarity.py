import zipfile, io
from pathlib import Path
import numpy as np

repo_root = Path(__file__).resolve().parent
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import compute_eer, predict_calibrated_eer, fit_calibration_models

def read_zip(p):
    scores = {}
    with zipfile.ZipFile(p) as zf:
        for n in zf.namelist():
            if n.endswith('.txt'):
                for line in zf.read(n).decode('utf-8').strip().split('\n'):
                    if line.strip():
                        pair_id, sc = line.strip().split()
                        scores[f"{n}:{pair_id}"] = float(sc)
    return scores

def main():
    v17 = read_zip("nayeem_v17_transductive_tta/output/submission_v17_transductive_tta.zip")
    calibrators = fit_calibration_models()

    tasks = [
        ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt", "no_gender/English_test.txt"),
        ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt", "no_gender/Bangla_test.txt"),
        ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt", "gender/English_test.txt"),
        ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt", "gender/Bangla_test.txt"),
    ]

    out_zip = Path("nayeem_v17_transductive_tta/output/submission_v17_calibrated_distance.zip")
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for track, lang, cond, mem, _ in tasks:
            pids = [k.split(':', 1)[1] for k in v17.keys() if k.startswith(mem)]
            buf = io.StringIO()
            for p in pids:
                sc = v17[f"{mem}:{p}"]
                buf.write(f"{p} {1.0 - sc:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    res = predict_calibrated_eer(out_zip, calibrators)
    print("=" * 80)
    print(" V17 TRANSDUCTIVE TTA REPORT (DISTANCE POLARITY ALIGNED)")
    print("=" * 80)
    print(f" Raw V3 Proxy Average EER:       {res['raw_proxy_avg']:.2f}%")
    print(f" Calibrated Predicted Dev EER:   {res['calibrated_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m, _) in enumerate(tasks):
        print(f"  {t:<10} / {l:<7}: Raw={res['raw_cells'][i]:5.2f}% | Predicted Real={res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()
