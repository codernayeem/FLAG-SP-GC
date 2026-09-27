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

def build_blend():
    v13 = read_zip("nayeem_v13_prototype_cluster/submission_v13_prototype_cluster.zip")
    v16 = read_zip("nayeem_v16_optimal_transport/submission_v16_optimal_transport.zip")

    tasks = [
        ("no_gender", "English", "heard", "no_gender/sub_score_v4_English_heard.txt"),
        ("no_gender", "Bangla", "unheard", "no_gender/sub_score_v4_Bangla_unheard.txt"),
        ("gender", "English", "heard", "gender/sub_score_v4_English_heard.txt"),
        ("gender", "Bangla", "unheard", "gender/sub_score_v4_Bangla_unheard.txt"),
    ]

    out_zip = Path("nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip")
    calibrators = fit_calibration_models()

    fused_dict = {}
    for track, lang, cond, mem in tasks:
        pids = [k.split(':', 1)[1] for k in v13.keys() if k.startswith(mem)]
        s13 = np.array([v13[f"{mem}:{p}"] for p in pids])
        s16 = np.array([v16[f"{mem}:{p}"] for p in pids])
        r13 = rankdata(s13) / len(s13)
        r16 = rankdata(s16) / len(s16)
        fused = 0.90 * r13 + 0.10 * r16
        fused_dict[mem] = dict(zip(pids, fused))

    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for mem, s_dict in fused_dict.items():
            buf = io.StringIO()
            for p, s in s_dict.items():
                buf.write(f"{p} {s:.6f}\n")
            zf.writestr(mem, buf.getvalue().encode('utf-8'))

    res = predict_calibrated_eer(out_zip, calibrators)
    print("=" * 80)
    print(" V16 OPTIMAL BLEND REPORT (90% Prototype Cluster + 10% Sinkhorn OT)")
    print("=" * 80)
    print(f" Official V10 CodaBench Real:     28.45%  -->  V16 Predicted Real: {res['calibrated_avg']:.2f}%")
    print(f" Official V10 Raw Proxy EER:       7.06%  -->  V16 Raw Proxy:     {res['raw_proxy_avg']:.2f}%")
    print("-" * 80)
    for i, (t, l, c, m) in enumerate(tasks):
        print(f"  {t:<10} / {l:<7}: Raw={res['raw_cells'][i]:5.2f}% | Predicted Real={res['calibrated_cells'][i]:5.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    build_blend()
