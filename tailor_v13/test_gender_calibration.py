"""Analyze gender similarity distributions and test intra-gender calibration."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from tv1 import data as D
from tv2 import evallists as EL
from flag.submit import read_zip

REPO = Path(__file__).resolve().parents[1]

# 1. Load labels and pairs
ev = EL.pairs("eval")
labels_df = pd.read_csv(REPO / "ground_truth_v0/eval/labels.csv", dtype={"pair_id": str})
m_ev = ev.merge(labels_df[["pair_id", "label", "track", "lang"]], on=["pair_id", "track", "lang"], how="inner")

def calc_eer(y, sim):
    fpr, tpr, _ = roc_curve(y, sim)
    return float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

def eval_sim(sim_vals):
    eers = {}
    for (tr, la), g in m_ev.groupby(["track", "lang"]):
        idx = g.index.to_numpy()
        lab = g.label.to_numpy()
        eers[(tr, la)] = 100 * calc_eer(lab, sim_vals[idx])
    cells = [eers[("no_gender", "English")], eers[("no_gender", "Bangla")], eers[("gender", "English")], eers[("gender", "Bangla")]]
    return float(np.mean(cells)), eers

# 2. Get p_male for each pair
n = len(m_ev)
source = "lists_eval"
pf = D.p_male("face", np.array([source] * n), m_ev.face_sha1.to_numpy())
pv = D.p_male("voice", np.array([source] * n), m_ev.voice_sha1.to_numpy())
p_pair_male = 0.5 * (pf + pv)

# Load a strong submission
zip_path = REPO / "subs/eval/ens_eval/ens__best_trio_1992.zip"
sub = read_zip(zip_path)
sim_vec = np.full(len(ev), np.nan)
for (t, lang), s in sub.items():
    m = ((ev.track == t) & (ev.lang == lang)).to_numpy()
    sim_vec[m] = -s.reindex(ev.pair_id[m].to_numpy()).to_numpy()

base_score, base_eers = eval_sim(sim_vec)
print(f"Base Ensemble ({zip_path.name}): Overall = {base_score:.4f}%")
for k, v in base_eers.items():
    print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")

# Analyze distributions on gender lists
print("\n--- Gender List Distributions ---")
for track, lang in [("gender", "English"), ("gender", "Bangla")]:
    mask = (m_ev.track == track) & (m_ev.lang == lang)
    sub_df = m_ev[mask].copy()
    sub_sim = sim_vec[mask]
    sub_pm = p_pair_male[mask]
    
    is_male = sub_pm > 0.5
    print(f"\n{track} {lang}: Total {len(sub_df)}, Males={is_male.sum()}, Females={(~is_male).sum()}")
    for gname, gmask in [("Male", is_male), ("Female", ~is_male)]:
        pos = sub_sim[gmask & (sub_df.label == 1)]
        neg = sub_sim[gmask & (sub_df.label == 0)]
        print(f"  {gname:6s}: Pos mean={pos.mean():.4f} std={pos.std():.4f} (n={len(pos)}) | Neg mean={neg.mean():.4f} std={neg.std():.4f} (n={len(neg)})")
        if len(pos) > 0 and len(neg) > 0:
            sub_y = sub_df.label[gmask].to_numpy()
            sub_s = sub_sim[gmask]
            sub_eer = 100 * calc_eer(sub_y, sub_s)
            print(f"          Separate Intra-{gname} EER: {sub_eer:.2f}%")

# Test calibrated similarity
print("\n--- Testing Shift / Centering on Gender Track ---")
best_overall = base_score
best_shift = None
is_gender = (m_ev.track == "gender").to_numpy()

# Since females have lower baseline cosine, adding an offset to female pairs (or subtracting from male pairs)
for offset in np.linspace(-0.15, 0.15, 61):
    # female pairs: boost similarity by offset * (1 - p_pair_male)
    mod_sim = sim_vec.copy()
    # Apply only to gender track
    delta = offset * (1.0 - p_pair_male) * is_gender
    mod_sim += delta
    score, per = eval_sim(mod_sim)
    if score < best_overall:
        best_overall = score
        best_shift = (offset, per)

if best_shift:
    print(f"Best Female Boost Offset: {best_shift[0]:.4f} -> Overall EER: {best_overall:.4f}%")
    for k, v in best_shift[1].items():
        print(f"   {k[0]:10s} {k[1]:10s}: {v:.2f}%")
else:
    print("No simple linear shift improved overall EER.")

# Test non-linear / discrete male-female threshold shift
for off in np.linspace(-0.15, 0.15, 61):
    mod_sim = sim_vec.copy()
    # discrete: if p_pair_male < 0.5, shift by off
    mod_sim += off * (p_pair_male < 0.5) * is_gender
    score, per = eval_sim(mod_sim)
    if score < best_overall:
        best_overall = score
        best_shift = (off, per)
        print(f"Discrete Shift {off:.4f} -> Overall EER: {best_overall:.4f}%: { {k: round(v, 2) for k, v in per.items()} }")

