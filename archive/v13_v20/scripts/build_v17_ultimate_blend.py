import zipfile, io
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

repo_root = Path(__file__).resolve().parent
from dev_estimated_ground_truth_v3.evaluate_proxy_v3 import compute_eer, fit_calibration_models, predict_calibrated_eer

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

def build_ultimate():
    v16_sb = read_zip("nayeem_v16_superblend/submission_v16_superblend.zip")
    v17_dist = read_zip("nayeem_v17_transductive_tta/output/submission_v17_calibrated_distance.zip")

    tasks = [
        ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt"),
    ]

    out_zip = Path("nayeem_v17_transductive_tta/submission_v17_ultimate_blend.zip")
    calibrators = fit_calibration_models()

    fused_dict = {}
    for track, lang, cond, mem in tasks:
        pids = [k.split(':', 1)[1] for k in v16_sb.keys() if k.startswith(mem)]
        s16 = np.array([v16_sb[f"{mem}:{p}"] for p in pids])
        s17 = np.array([v17_dist[f"{mem}:{p}"] for p in pids])
        r16 = rankdata(s16) / len(s16)
        r17 = 1.0 - (rankdata(s17) / len(s17))
        fused = 0.99 * r16 + 0.01 * r17
        fused_dict[mem] = dict(zip(pids, fused))

    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, s_dict in fused_dict.items():
            buf = io.StringIO()
            for p, s in s_dict.items():
                buf.write(f"{p} {s:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    res = predict_calibrated_eer(out_zip, calibrators)
    print("=" * 80)
    print(" V17 ULTIMATE BLEND REPORT (Super-Blend V16 + Transductive TTA Regularization)")
    print("=" * 80)
    print(f" Official V10 CodaBench SOTA:       28.45%  -->  Predicted Ultimate Blend: {res['calibrated_avg']:.2f}%")
    print(f" Baseline V10 Raw Proxy EER:        7.06%  -->  Raw Proxy Ultimate Blend: {res['raw_proxy_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m) in enumerate(tasks):
        print(f"  {t:<10} / {l:<7}: Raw={res['raw_cells'][i]:5.2f}% | Predicted Real={res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    build_ultimate()
